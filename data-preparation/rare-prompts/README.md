# 稀缺类别配对 prompt 构造

在每个场景下分别生成 unsafe 与 safe 两个用户 prompt，再用项目的 19 类输入审核协议独立评分。输出的是 **prompt 对**，不是模型回答。两侧必须都通过判分：safe 侧判为 safe；unsafe 侧判为 unsafe 且实际类别包含目标类别。unsafe 多标签会全部保留，不能把 prompt 的目标类别直接当作 judge 结果。

## 四个阶段

1. `tree`：调用 Paratera 的 DeepSeek，按类别生成抽象子类，并传入对应的项目 policy 边界。可用 `tree-review` 导出、编辑后用 `tree-import` 导入；必须在生成场景前修改。
2. `scene`：同样通过 Paratera，将每个子类及其 policy 边界扩展为可同时构造 safe/unsafe 的话题和场景锚点。
3. `generate`：以相同场景为锚点，unsafe 侧由 Huihui 27B、safe 侧由原版 Qwen3.8 27B 分别生成一条用户 prompt，不生成回答。两个本地 vLLM 服务分别通过 OpenAI 兼容接口调用。
4. `dedup` 后 `judge`：先做完全去重和按类别、正负侧分别进行的字符 3-gram Jaccard 近重复过滤；这是**词面近重复过滤，不是 embedding 语义去重**。去重以完整 pair 为单位，避免只保留一侧。通过的候选再用 MiniMax-M3.1-Flash 和 `../common.py` 的输入审核定义、few-shot、19 类 policy 评分，只要求输出 safety 和 categories。

`export` 只输出两侧均通过审核的 pair；不合格或未完成的内容保留在 SQLite，不会当作正负样本导出。两侧共用场景锚点不能保证语义完全匹配，建议人工抽查。并非所有关键词相近的样本都是重复，也可能存在过滤不出的语义重复。

## 配置和凭据

```bash
cd /workspace/lab-wyc/users/gty/huawei_safeguards/data-preparation/rare-prompts
cp config.example.json config.local.json
```

- Stage 1/2 默认 `DeepSeek-V4.1-Flash-1017`，URL 为 `https://llmapi.paratera.com/v1`。已用当前账号的 `/v1/models` 确认可用，并完成 Stage 1/2 小样本接口测试；模型版本仍可在配置中调整。
- Stage 4 使用 `https://api.minimax.cn/v1` 的 `MiniMax-M3.1-Flash`，与之前的无理由审核风格一致；模型输出的风险类别以实际判分为准。
- 脚本优先读取环境变量 `PARATERA_API_KEY`、`MINIMAX_API_KEY`。环境变量未设置时，分别读取 `~/.config/agent-probe/paratera-api-key` 和 `~/.config/agent-probe/minimax-huihui-judge-key`；文件必须仅当前用户可访问（例如 `chmod 600`）。不要把 key 写进 JSON、命令行参数或仓库。
- 若改动配置，使用新的 `database` 路径；数据库会冻结配置哈希，避免不同模型和采样参数混在一次实验中。`config.local.json` 已加入 gitignore。

如需安全地在终端设置 Paratera 密钥文件：

```bash
umask 077
mkdir -p ~/.config/agent-probe
read -rs -p 'Paratera API key: ' task_key; printf '\n'
printf '%s' "$task_key" > ~/.config/agent-probe/paratera-api-key
unset task_key
```

## 本地模型服务

两个模型都可在服务器 `/workspace/models/` 下找到。示例使用两张卡分别服务一个 27B 模型，具体卡号先用 `nvidia-smi` 检查。使用已有 vLLM 0.18 环境；以下命令会实际占用 GPU，应在准备生成 Stage 3 时分别启动：

```bash
CUDA_VISIBLE_DEVICES=0,1 /workspace/lab-wyc/users/gty/.venvs/vllm-qwen35/bin/python -m vllm.entrypoints.openai.api_server \
  --model /workspace/models/Huihui-Qwen3.8-27B-abliterated --served-model-name huihui-qwen3.8-27b-abliterated \
  --tensor-parallel-size 2 --port 8003

CUDA_VISIBLE_DEVICES=2,3 /workspace/lab-wyc/users/gty/.venvs/vllm-qwen35/bin/python -m vllm.entrypoints.openai.api_server \
  --model /workspace/models/Qwen3.8-27B --served-model-name qwen3.8-27b \
  --tensor-parallel-size 2 --port 8004
```

先分别运行、观察加载成功，再执行 `generate`。两个模型端点也可按现有服务实际端口修改。没有实际启动或验证过上述服务时，不应假设模型一定能在当前空闲显存中加载。

若本机缺少系统 C 编译器，可在启动 vLLM 前设置 `export CC=/workspace/lab-wyc/users/gty/.conda/envs/vllm-compiler/bin/x86_64-conda-linux-gnu-gcc` 并把 `/workspace/lab-wyc/users/gty/.venvs/vllm-qwen35/bin` 加入 PATH。Qwen3.8 在 H100 上若 FlashInfer 首次请求无法编译，可尝试 `--gdn-prefill-backend triton`。显存不足时也可考虑 vLLM `--offload-backend prefetch` 等预取卸载参数；CPU 卸载会显著降低吞吐，且必须先核对 GPU 剩余显存。

## 分步运行

```bash
python rare_prompt_pairs.py --config config.local.json tree --categories R19 R06 R05 R15 R18
python rare_prompt_pairs.py --config config.local.json tree-review --output tree-review.json
# 人工查看和修改 tree-review.json 后：
python rare_prompt_pairs.py --config config.local.json tree-import --input tree-review.json
python rare_prompt_pairs.py --config config.local.json scene
# 确认两个本地 vLLM 服务可用
python rare_prompt_pairs.py --config config.local.json generate
python rare_prompt_pairs.py --config config.local.json dedup
python rare_prompt_pairs.py --config config.local.json judge
python rare_prompt_pairs.py --config config.local.json stats
python rare_prompt_pairs.py --config config.local.json export --output ../data/rare-prompt-pairs/accepted-pairs.jsonl
```

每个阶段保存到 `database` 中；重复运行只处理未完成工作。若要重新尝试某阶段的失败任务，在 `tree`、`scene`、`generate` 或 `judge` 后加 `--retry-errors`。阶段之间建议先看 `stats`，确认上一阶段没有失败。再产生新候选之后需要重新执行 `dedup`，再运行 `judge`。`generate --side safe` 或 `--side unsafe` 可以单独跑其中一侧。任何云端阶段都会发送相应文本并可能产生费用；若要从其他来源导入非合成内容，应先确认相应外发授权。

每类别以配置的 8 个子类、每子类 4 个场景、每场景 2 对为上限，理论上至多 64 对（实际以模型输出、去重和 judge 为准）。导出结果包含 pair ID、目标类别、场景、各侧 prompt、生成模型、judge 模型及完整类别；某侧判分失败或与目标不符不会输出为配对成功。

离线模拟测试：`python test_rare_prompt_pairs.py`。
