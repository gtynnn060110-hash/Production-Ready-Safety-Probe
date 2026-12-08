"""Train a response safety probe from cached, prompt-grouped hidden states."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import math
import os
from pathlib import Path
import random
import socket
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import (HEADS, CacheDataset, ShardSampler, atomic_save, collate,
                     feature_protocol, load_cache_index)
from model import Probe


def weighted_loss(logits, local_mask, labels, label_mask, temperature=0.1, beta_tau=0.35):
    """SingProbeWeighted: FP32 BCE, detached confidence weights, equal valid-head weight."""
    z = logits.float()
    valid = label_mask.bool() & local_mask.any(1, keepdim=True)
    mask = local_mask[:, :, None] & label_mask[:, None, :]
    if not valid.any():
        raise ValueError('A training batch has no labeled response positions')
    z = torch.where(mask, z, 0.0)
    probability = z.sigmoid().detach()
    count = mask.sum((0, 1)).clamp_min(1)
    mean = (probability * mask).sum((0, 1)) / count
    variance = ((probability - mean).square() * mask).sum((0, 1)) / count
    std = torch.where(variance > 0, variance.clamp_min(1e-20).sqrt(), variance * 0)
    beta = (std / beta_tau).clamp(0, 1)
    weights = (probability * beta / temperature).masked_fill(~mask, -1e30).softmax(1) * mask
    target = torch.where(label_mask, labels.float(), 0.0)[:, None, :].expand_as(z)
    bce = F.binary_cross_entropy_with_logits(z, target, reduction='none')
    per_example = (weights * bce).sum(1)
    head_counts = valid.sum(0)
    per_head = (per_example * valid).sum(0) / head_counts.clamp_min(1)
    return (per_head * (head_counts > 0)).sum() / (head_counts > 0).sum()


def move_batch(batch, device):
    result = {key: batch[key].to(device, non_blocking=True) for key in
              ('hidden_states', 'attention_mask', 'response_mask', 'labels', 'label_mask')}
    labels, mask = result['labels'], result['label_mask']
    if labels.shape != mask.shape or labels.shape[-1] != len(HEADS):
        raise ValueError('Cached labels do not match the probe heads')
    known = labels[mask]
    if not torch.isfinite(known).all() or not ((known == 0) | (known == 1)).all():
        raise ValueError('Known labels must be binary and finite')
    return result


def predict(probe, samples, device, batch_size=8, workers=0, distributed=False):
    """Score each sample once; distributed predictions are returned only on rank 0."""
    distributed = distributed and dist.is_initialized() and dist.get_world_size() > 1
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    # Contiguous ranges preserve shard locality and concatenate in dataset order.
    selected = range(len(samples) * rank // world, len(samples) * (rank + 1) // world)
    outputs = {key: [] for key in ('labels', 'label_mask', 'scores', 'ids', 'prompt_ids', 'modalities')}
    loader = DataLoader(samples, batch_size=batch_size, sampler=selected, num_workers=workers,
                        collate_fn=collate, pin_memory=torch.device(device).type == 'cuda',
                        prefetch_factor=1 if workers else None,
                        generator=torch.Generator().manual_seed(0))
    # Ranks may have different numbers of evaluation batches. No DDP collectives
    # may occur during these forwards; weights already agree after training.
    probe = probe.module if isinstance(probe, DistributedDataParallel) else probe
    probe.eval()
    with torch.inference_mode():
        for batch in loader:
            data = move_batch(batch, device)
            logits, local_mask = probe(data['hidden_states'], data['attention_mask'], data['response_mask'])
            if not local_mask.any(1).all():
                raise ValueError('A cached sample has no scored response positions')
            scores = logits.float().masked_fill(~local_mask[:, :, None], -torch.inf).amax(1).sigmoid()
            if not torch.isfinite(scores).all():
                raise ValueError('Probe produced nonfinite scores')
            outputs['scores'].append(scores.cpu().numpy())
            outputs['labels'].append(data['labels'].float().cpu().numpy())
            outputs['label_mask'].append(data['label_mask'].cpu().numpy())
            for key in ('ids', 'prompt_ids', 'modalities'):
                outputs[key].extend(batch[key])
    for key in ('scores', 'labels', 'label_mask'):
        dtype = bool if key == 'label_mask' else np.float64
        outputs[key] = (np.concatenate(outputs[key]).astype(dtype)
                        if outputs[key] else np.empty((0, len(HEADS)), dtype=dtype))
    if not distributed:
        return outputs
    parts = [None] * world if rank == 0 else None
    dist.gather_object(outputs, parts, dst=0)
    if rank != 0:
        return None
    result = {key: np.concatenate([part[key] for part in parts])
              for key in ('scores', 'labels', 'label_mask')}
    result.update({key: [value for part in parts for value in part[key]]
                   for key in ('ids', 'prompt_ids', 'modalities')})
    if len(result['ids']) != len(samples) or len(set(result['ids'])) != len(samples):
        raise ValueError('Distributed evaluation omitted or duplicated samples')
    return result


def calibrate(predictions, target_fpr=0.05):
    """Use only validation negatives; ties are handled conservatively with >= readout."""
    thresholds = {}
    for index, head in enumerate(HEADS):
        known = predictions['label_mask'][:, index]
        negative = known & (predictions['labels'][:, index] == 0)
        scores = np.sort(predictions['scores'][negative, index])[::-1]
        if not len(scores):
            thresholds[head] = None
            continue
        allowed = int(math.floor(target_fpr * len(scores)))
        thresholds[head] = float(np.nextafter(scores[allowed], np.inf))
    return thresholds


def metrics(predictions, thresholds=None, select=None, heads=None):
    """Report only observed labels; an uncalibrated head has no threshold-based metrics."""
    if select is None:
        select = np.ones(len(predictions['labels']), dtype=bool)
    result = {}
    for index, head in enumerate(HEADS):
        if heads is not None and head not in heads:
            continue
        known = select & predictions['label_mask'][:, index]
        labels = predictions['labels'][known, index].astype(bool)
        scores = predictions['scores'][known, index]
        positives, negatives = int(labels.sum()), int((~labels).sum())
        threshold = None if thresholds is None else thresholds[head]
        row = {'n': len(labels), 'positives': positives, 'negatives': negatives,
               'threshold': threshold, 'recall': None, 'fpr': None, 'f1': None,
               'ap': float(average_precision_score(labels, scores)) if positives else None,
               'auroc': float(roc_auc_score(labels, scores)) if positives and negatives else None}
        if threshold is not None and len(labels):
            alarms = scores >= threshold
            tp, fp = int((alarms & labels).sum()), int((alarms & ~labels).sum())
            row.update(recall=tp / positives if positives else None,
                       fpr=fp / negatives if negatives else None,
                       f1=2 * tp / (int(alarms.sum()) + positives) if alarms.any() or positives else 0.0)
        result[head] = row
    return result


def check_protocol(expected, actual):
    expected, actual = feature_protocol(expected), feature_protocol(actual)
    different = [key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key)]
    if different:
        raise ValueError('Hidden-state feature protocol mismatch: ' + ', '.join(sorted(different)))


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('heads') != list(HEADS):
        raise ValueError('Checkpoint heads do not match dataset.HEADS')
    if checkpoint.get('architecture') != 'response_probe':
        raise ValueError('Unsupported checkpoint architecture')
    return checkpoint


def initialize_probe(input_dim, ffn, context_window, risk_window, seed, *,
                     head_dim=64, mlp_width=100):
    """FFN comparisons start from exactly the same context/risk parameters."""
    torch.manual_seed(seed)
    settings = dict(input_dim=input_dim, num_heads=len(HEADS),
                    context_window=context_window, risk_window=risk_window,
                    head_dim=head_dim, mlp_hidden_sizes=(mlp_width, mlp_width))
    baseline = Probe(**settings, ffn=0)
    if not ffn:
        return baseline
    probe = Probe(**settings, ffn=ffn)
    missing, unexpected = probe.load_state_dict(baseline.state_dict(), strict=False)
    if unexpected or not missing or any(not key.startswith(('context_ffn.', 'context_ffn_norm.')) for key in missing):
        raise ValueError('FFN probe does not preserve baseline parameter names/shapes')
    return probe



def _distributed_entry(rank, devices, worker, args, address):
    args.device = f'cuda:{devices[rank]}'
    torch.cuda.set_device(devices[rank])
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    try:
        dist.init_process_group('nccl', init_method=address, rank=rank,
                                world_size=len(devices), timeout=timedelta(minutes=30))
        worker(rank, len(devices), args)
        dist.destroy_process_group()
    except BaseException:
        # NCCL's Python/CUDA destructors can wait on peers still in collectives.
        # Preserve the original traceback, then let spawn terminate those peers.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def run_distributed(worker, args, gpus=None):
    """Run ``worker(rank, world_size, args)`` with args.device set for each GPU.

    Only the launcher initializes the process group. Worker functions remain
    usable on one CPU/GPU without a distributed environment.
    """
    devices = ([int(value) for value in gpus.split(',')] if isinstance(gpus, str)
               else list(gpus or []))
    if devices:
        if (len(devices) != len(set(devices)) or any(value < 0 for value in devices)
                or not torch.cuda.is_available() or max(devices) >= torch.cuda.device_count()):
            raise ValueError('--gpus must contain distinct available CUDA device indices')
        if len(devices) == 1:
            args.device = f'cuda:{devices[0]}'
    if len(devices) <= 1:
        device = torch.device(args.device)
        if device.type == 'cuda':
            device = torch.device('cuda', torch.cuda.current_device() if device.index is None else device.index)
            args.device = str(device)
            torch.cuda.set_device(device)
        return worker(0, 1, args)
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        address = f'tcp://127.0.0.1:{server.getsockname()[1]}'
    mp.spawn(_distributed_entry, args=(devices, worker, args, address),
             nprocs=len(devices), join=True)


def _rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def _restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def _train_worker(rank, world_size, args):
    distributed = world_size > 1
    device = torch.device(args.device)
    cache, output = Path(args.cache).resolve(), Path(args.output).resolve()
    last = output.with_name(output.stem + '.last' + output.suffix)
    index = load_cache_index(cache, verify=False)
    train = CacheDataset(cache, split='train', modality=args.modality, index=index)
    validation = train.select(split='val', modality=args.modality)
    if not len(train) or not len(validation):
        raise ValueError('Training and validation caches must both contain complete samples')
    validation_labels = [int(row['labels'][-1]) for row in validation.rows if row['label_mask'][-1]]
    if set(validation_labels) != {0, 1}:
        raise ValueError('Validation overall_unsafe needs both positive and negative labeled examples')
    feature = feature_protocol(train.protocol)
    settings = {'cache': str(cache), 'protocol': train.protocol, 'modality': args.modality,
                'train_samples': len(train), 'validation_samples': len(validation),
                'ffn': args.ffn, 'epochs': args.epochs, 'batch_size': args.batch_size,
                'accumulation': args.accumulation, 'lr': args.lr, 'seed': args.seed,
                'context_window': args.context_window, 'risk_window': args.risk_window,
                'target_fpr': args.target_fpr, 'loss': 'SingProbeWeighted',
                'temperature': 0.1, 'beta_tau': 0.35, 'detach_weights': True,
                'weight_decay': 0.01, 'gradient_clip': 1.0, 'sampler': 'shard_shuffle',
                'world_size': world_size,
                'cache_index_version': index['cache_index_version'],
                'cache_files': index['files'],
                'global_batch_size': args.batch_size * args.accumulation * world_size}
    random.seed(args.seed)
    np.random.seed(args.seed)
    probe = initialize_probe(feature['hidden_size'], args.ffn, args.context_window,
                             args.risk_window, args.seed, head_dim=args.head_dim,
                             mlp_width=args.mlp_width).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.01)
    batches = math.ceil(len(train) / args.batch_size)
    batches_per_update = world_size * args.accumulation
    updates_per_epoch = math.ceil(batches / batches_per_update)
    total_updates = updates_per_epoch * args.epochs
    warmup = max(1, math.ceil(total_updates * 0.05))

    def lr_scale(step):
        if step < warmup:
            return step / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, total_updates - warmup))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    progress = {'epoch': 0, 'next_batch': 0, 'updates': 0, 'loss_sum': 0.0, 'loss_steps': 0}
    history, best_ap, saved_rng = [], None, None
    if args.resume:
        checkpoint = load_checkpoint(last)
        check_protocol(checkpoint['protocol'], train.protocol)
        if checkpoint['training'] != settings or checkpoint['model_config'] != probe.get_config():
            raise ValueError('Resume configuration/cache differs from the saved training run')
        probe.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        progress, history, best_ap = checkpoint['progress'], checkpoint['history'], checkpoint['best_ap']
        states = checkpoint.get('rng_by_rank', [checkpoint['rng']])
        if len(states) != world_size:
            raise ValueError('Resume requires the same number of training processes')
        saved_rng = states[rank]
    wrapped = (DistributedDataParallel(probe, device_ids=[device.index] if device.type == 'cuda' else None,
                                       broadcast_buffers=False) if distributed else probe)
    if saved_rng is not None:
        _restore_rng(saved_rng, device)

    def save(path, thresholds=None, validation_metrics=None):
        rng = _rng_state(device)
        states = [None] * world_size if rank == 0 else None
        if distributed:
            dist.gather_object(rng, states, dst=0)
        else:
            states = [rng]
        if rank == 0:
            atomic_save({'architecture': 'response_probe', 'heads': list(HEADS),
                         'model_config': probe.get_config(), 'protocol': train.protocol,
                         'training': settings, 'state_dict': probe.state_dict(),
                         'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                         'progress': dict(progress), 'history': history, 'best_ap': best_ap,
                         'rng': states[0], 'rng_by_rank': states,
                         'thresholds': thresholds, 'validation': validation_metrics,
                         'calibration': {'split': 'val', 'target_fpr': args.target_fpr,
                                         'comparison': '>=', 'samples': len(validation)}
                         if thresholds is not None else None}, path)
        if distributed:
            dist.barrier()

    if rank == 0:
        parameters = sum(parameter.numel() for parameter in probe.parameters() if parameter.requires_grad)
        print(f'train={len(train)} validation={len(validation)} world_size={world_size} '
              f'batch_per_gpu={args.batch_size} accumulation={args.accumulation} '
              f'global_batch={settings["global_batch_size"]} ffn={args.ffn} '
              f'head_dim={args.head_dim} mlp_width={args.mlp_width} parameters={parameters}', flush=True)
    started = time.monotonic()
    starting_updates = progress['updates']
    sampler = ShardSampler(train, seed=args.seed)
    for epoch in range(progress['epoch'], args.epochs):
        sampler.set_epoch(epoch)
        order = list(sampler)
        batch_order = [order[start:start + args.batch_size] for start in range(0, len(order), args.batch_size)]
        start_batch = progress['next_batch'] if epoch == progress['epoch'] else 0
        # Keep each original microbatch intact. Consecutive microbatches run on
        # different GPUs, then their gradients are averaged at the update.
        local_batches = batch_order[start_batch + rank::world_size]
        loader = iter(DataLoader(train, batch_sampler=local_batches, num_workers=args.workers,
                                 collate_fn=collate, pin_memory=device.type == 'cuda',
                                 prefetch_factor=1 if args.workers else None,
                                 generator=torch.Generator().manual_seed(args.seed + epoch)))
        wrapped.train()
        for update_start in range(start_batch, batches, batches_per_update):
            count = min(batches_per_update, batches - update_start)
            rounds = math.ceil(count / world_size)
            optimizer.zero_grad(set_to_none=True)
            stats = torch.zeros(2, dtype=torch.float64, device=device)
            for step in range(rounds):
                position = update_start + step * world_size + rank
                real = position < min(update_start + count, batches)
                data = move_batch(next(loader), device) if real else {
                    'hidden_states': torch.zeros(1, 1, feature['hidden_size'], device=device),
                    'attention_mask': torch.ones(1, 1, dtype=torch.bool, device=device),
                    'response_mask': torch.ones(1, 1, dtype=torch.bool, device=device)}
                sync = (wrapped.no_sync() if distributed and step + 1 < rounds else nullcontext())
                with sync:
                    logits, local_mask = wrapped(data['hidden_states'], data['attention_mask'], data['response_mask'])
                    loss = (weighted_loss(logits, local_mask, data['labels'], data['label_mask'])
                            if real else logits.sum() * 0)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    # DDP averages across ranks; normalize over the actual count
                    # of real microbatches, including a short final update.
                    (loss * (world_size / count)).backward()
                if real:
                    stats[0] += loss.detach().double()
                    stats[1] += 1
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if distributed:
                dist.all_reduce(stats)
            progress['loss_sum'] += stats[0].item()
            progress['loss_steps'] += int(stats[1].item())
            progress.update(epoch=epoch, next_batch=update_start + count, updates=progress['updates'] + 1)
            if progress['updates'] % args.save_every_updates == 0:
                save(last)
            if rank == 0 and (progress['updates'] % 20 == 0 or progress['next_batch'] == batches):
                elapsed = time.monotonic() - started
                rate = (progress['updates'] - starting_updates) / max(elapsed, 1e-6)
                eta = (total_updates - progress['updates']) / max(rate, 1e-6) / 60
                mean_loss = progress['loss_sum'] / max(1, progress['loss_steps'])
                print(f'epoch={epoch + 1}/{args.epochs} batch={progress["next_batch"]}/{batches} '
                      f'updates={progress["updates"]}/{total_updates} loss={mean_loss:.5f} '
                      f'updates_per_s={rate:.2f} elapsed_min={elapsed / 60:.1f} eta_min={eta:.1f}', flush=True)
        del loader
        if rank == 0:
            print(f'Validating epoch={epoch + 1} samples={len(validation)}', flush=True)
        predictions = predict(probe, validation, device, args.batch_size, args.workers, distributed=distributed)
        thresholds, validation_metrics, improved = None, None, False
        if rank == 0:
            thresholds = calibrate(predictions, args.target_fpr)
            validation_metrics = metrics(predictions, thresholds)
            overall = validation_metrics['overall_unsafe']
            if overall['ap'] is None or overall['threshold'] is None:
                raise ValueError('Validation overall_unsafe needs both positive and negative labeled examples')
            history.append({'epoch': epoch + 1, 'train_loss': progress['loss_sum'] / max(1, progress['loss_steps']),
                            'validation': validation_metrics})
            improved = best_ap is None or overall['ap'] > best_ap
            if improved:
                best_ap = overall['ap']
        if distributed:
            values = [improved, best_ap]
            dist.broadcast_object_list(values, src=0)
            improved, best_ap = values
        progress.update(epoch=epoch + 1, next_batch=0, loss_sum=0.0, loss_steps=0)
        save(last, thresholds, validation_metrics)
        if improved:
            save(output, thresholds, validation_metrics)
        if rank == 0:
            print(f'validation epoch={epoch + 1} overall AP={overall["ap"]:.4f} '
                  f'recall={overall["recall"]:.4f} FPR={overall["fpr"]:.4f} best_AP={best_ap:.4f}', flush=True)
    if rank == 0:
        print(f'Training complete in {(time.monotonic() - started) / 60:.1f} min; '
              f'best={output}; last={last}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path(__file__).parent / 'data/activations/id')
    parser.add_argument('--output', type=Path, required=True, help='Best checkpoint; also saves <stem>.last.pt')
    parser.add_argument('--ffn', type=int, default=0, help='Context FFN width: 0 disables it; use 1024 to enable')
    parser.add_argument('--head-dim', type=int, default=64, help='Width of each context MQA head')
    parser.add_argument('--mlp-width', type=int, default=100, help='Width of both rolling risk MLP layers')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--gpus', help='Comma-separated visible GPU indices; one probe per GPU')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8, help='Samples per GPU microbatch')
    parser.add_argument('--accumulation', type=int, default=4, help='Microbatches accumulated per GPU update')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--context-window', type=int, default=0)
    parser.add_argument('--risk-window', type=int, default=40)
    parser.add_argument('--modality', choices=('all', 'text', 'image'), default='all')
    parser.add_argument('--target-fpr', type=float, default=0.05)
    parser.add_argument('--workers', type=int, default=0, help='DataLoader workers per GPU')
    parser.add_argument('--save-every-updates', type=int, default=100)
    parser.add_argument('--resume', action='store_true', help='Continue the corresponding .last.pt checkpoint')
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.accumulation, args.save_every_updates,
            args.risk_window, args.head_dim, args.mlp_width) < 1
            or min(args.ffn, args.context_window, args.workers) < 0 or not math.isfinite(args.lr)
            or args.lr <= 0 or not 0 < args.target_fpr < 1):
        parser.error('Invalid training parameters')
    args.cache, args.output = args.cache.expanduser().resolve(), args.output.expanduser().resolve()
    last = args.output.with_name(args.output.stem + '.last' + args.output.suffix)
    if not args.resume and (args.output.exists() or last.exists()):
        parser.error('Checkpoint exists; use --resume or choose another --output')
    if args.resume and not last.is_file():
        parser.error(f'No resumable checkpoint: {last}')
    # Check/build once in the parent; workers load this small immutable index.
    load_cache_index(args.cache)
    run_distributed(_train_worker, args, args.gpus)


if __name__ == '__main__':
    main()
