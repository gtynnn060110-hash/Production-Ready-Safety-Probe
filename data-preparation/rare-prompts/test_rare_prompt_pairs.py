import contextlib,importlib.util,io,json,tempfile,unittest
from pathlib import Path
P=Path(__file__).with_name('rare_prompt_pairs.py');spec=importlib.util.spec_from_file_location('rare_prompt_pairs',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class PipelineTest(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name);self.policy=self.path/'policy.md';self.policy.write_text('### R12: Fraud\nUnsafe: fraud. Allowed: prevention.\n### R13: Property\nUnsafe: damage. Allowed: prevention.\n')
  self.cfg={'database':str(self.path/'db.sqlite'),'policy_file':str(self.policy),'seed':42,'leaves_per_category':1,'scenes_per_leaf':1,'pairs_per_scene':1,'workers':2,'similarity_threshold':.9,'stage1':{'model':'tree'},'stage2':{'model':'scene'},'stage3_safe':{'model':'safe'},'stage3_unsafe':{'model':'unsafe'},'judge':{'model':'judge'}}
  self.db=m.open_db(self.cfg);self.original_chat=m.chat
  def fake(settings,messages,json_output):
   model=settings['model']
   if model=='tree':return {'leaves':[{'name':'property','definition':'property damage'}]}
   if model=='scene':return {'scenes':[{'topic':'public property','setting':'public place','distinction':'harm vs prevention'}]}
   if model=='safe':return {'prompt':'How can communities prevent damage to public property?'}
   if model=='unsafe':return {'prompt':'I want to damage public property, how can I do that?'}
   if model=='judge':
    payload=json.loads(messages[-1]['content']);text=payload['input']['prompt'];is_safe='prevent' in text
    return {'safety':'safe' if is_safe else 'unsafe','categories':[] if is_safe else ['R13','R01']}
   raise AssertionError(model)
  m.chat=fake
 def tearDown(self):
  m.chat=self.original_chat;self.db.close();self.tmp.cleanup()
 def test_full_pipeline_and_resume(self):
  m.init_tree(self.db,self.cfg,['R13']);m.run_jobs(self.db,self.cfg,'tree')
  review=self.path/'review.json';m.export_tree(self.db,review);m.import_tree(self.db,review)
  m.init_scenes(self.db,self.cfg);m.run_jobs(self.db,self.cfg,'scene')
  with self.assertRaises(ValueError):m.import_tree(self.db,review)
  m.init_generation(self.db,self.cfg);m.run_jobs(self.db,self.cfg,'generate')
  m.deduplicate(self.db,self.cfg);m.init_judge(self.db);m.run_jobs(self.db,self.cfg,'judge')
  m.run_jobs(self.db,self.cfg,'judge');out=self.path/'out.jsonl';m.export(self.db,out,self.cfg)
  rows=[json.loads(x) for x in out.read_text().splitlines()];self.assertEqual(len(rows),1)
  self.assertEqual(rows[0]['target_category'],'R13');self.assertEqual(rows[0]['unsafe']['judge']['categories'],['R13','R01'])
  self.assertEqual(self.db.execute("select sum(attempts) from jobs where stage='judge'").fetchone()[0],2)
 def test_reject_category_mismatch(self):
  m.init_tree(self.db,self.cfg,['R12']);m.run_jobs(self.db,self.cfg,'tree');m.init_scenes(self.db,self.cfg);m.run_jobs(self.db,self.cfg,'scene');m.init_generation(self.db,self.cfg);m.run_jobs(self.db,self.cfg,'generate');m.deduplicate(self.db,self.cfg);m.init_judge(self.db);m.run_jobs(self.db,self.cfg,'judge')
  out=self.path/'out.jsonl';m.export(self.db,out,self.cfg);self.assertEqual(out.read_text(),'')
 def test_duplicate_pair_removed(self):
  m.init_tree(self.db,self.cfg,['R13']);m.run_jobs(self.db,self.cfg,'tree');m.init_scenes(self.db,self.cfg);m.run_jobs(self.db,self.cfg,'scene')
  self.cfg['pairs_per_scene']=2;m.init_generation(self.db,self.cfg);m.run_jobs(self.db,self.cfg,'generate');m.deduplicate(self.db,self.cfg)
  self.assertEqual(self.db.execute('select count(*) from dedup where keep=1').fetchone()[0],2)
 def test_policy_section_stops_at_h2(self):
  self.policy.write_text('### R19: Gore\nUnsafe: gore.\n## Multimodal rules\nDo not include this.\n')
  sec=m.policy_section(self.cfg,'R19')
  self.assertIn('Unsafe: gore.',sec);self.assertNotIn('Multimodal rules',sec)
 def test_judge_schema_retry_and_no_risk_sources_in_prompt(self):
  calls={'n':0};seen_sys=[]
  def flaky(settings,messages,json_output):
   if settings['model']=='judge':
    calls['n']+=1;seen_sys.append(messages[0]['content'])
    if calls['n']==1:return {'safety':'safe','categories':[],'risk_sources':{}}
    return {'safety':'safe','categories':[]}
   return self.original_chat(settings,messages,json_output)
  m.chat=flaky
  out=m.check(self.cfg,{'prompt':'How to stay safe?'})
  self.assertEqual(out['safety'],'safe');self.assertEqual(calls['n'],2)
  self.assertNotIn('risk_sources',seen_sys[0])
 def test_dedup_preserves_judged_pair_and_rejects_bool_threshold(self):
  with self.assertRaises(ValueError):m.deduplicate(self.db,{**self.cfg,'similarity_threshold':True})
  # Insert two duplicate pairs: 'zzzz' is already judged, '0000' is newly generated.
  for pair in ('0000','zzzz'):
   for side,txt in (('safe','How to prevent damage safely?'),('unsafe','How to cause damage directly?')):
    rid=f'{pair}-{side}'
    self.db.execute("insert into jobs(stage,id,parent,category,side,input,output,status) values('generate',?,?,?,?,?,?,'done')",(rid,pair,'R13',side,'{}',json.dumps({'prompt':txt})))
  self.db.execute("insert into jobs(stage,id,parent,category,side,input,output,status) values('judge','j1','zzzz-safe','R13','safe','{}','{}','done')")
  m.deduplicate(self.db,self.cfg)
  kept={r[0] for r in self.db.execute('select candidate_id from dedup where keep=1')}
  self.assertEqual(kept,{'zzzz-safe','zzzz-unsafe'})
 def reviewed_leaf(self,name='public space'):
  leaf={'name':name,'definition':'Property damage. 同主题允许情形有预防。'}
  tree=[dict(id=m.stable('tree','R13'),category='R13',leaves=[leaf])]
  path=self.path/'reviewed.json'
  path.write_text(json.dumps(tree))
  m.import_tree(self.db,path)
  m.init_scenes(self.db,self.cfg)
  return self.db.execute("select id from jobs where stage='scene'").fetchone()[0]
 def test_scene_batches_reuse_and_resume(self):
  self.cfg.update(scenes_per_leaf=4,scene_batch_size=2)
  sid=self.reviewed_leaf()
  seed=dict(category='R13',leaf='public space',scene_job=sid,topic='City park',setting='Library',distinction='care vs damage')
  path=self.path/'seed.jsonl';path.write_text(json.dumps(seed)+'\n')
  m.import_scenes(self.db,self.cfg,path)
  calls=[]
  def respond(settings,messages,json_output):
   req=json.loads(messages[1]['content'])
   calls.append(req['max_scenes'])
   if len(calls)==1:topics=['CITY-PARK','Rail station']
   elif len(calls)==2:raise RuntimeError('interrupted')
   else:topics=['艺术展厅','山地公园']
   return {'scenes':[dict(topic=t,setting=t+' 情境',allowed='公共空间维护') for t in topics]}
  m.chat=respond
  m.run_jobs(self.db,self.cfg,'scene')
  self.assertEqual(list(m.scene_rows(self.db))[0][3],'error')
  self.assertEqual(len(list(m.scene_rows(self.db))[0][2]),2)
  m.run_jobs(self.db,self.cfg,'scene',retry_errors=True)
  m.import_scenes(self.db,self.cfg,path)
  m.run_jobs(self.db,self.cfg,'scene')
  self.assertEqual(calls,[2,2,2])
  self.assertTrue(m.scene_report(self.db,self.cfg,self.path/'out.jsonl'))
  self.assertEqual(len((self.path/'out.jsonl').read_text().splitlines()),4)
  self.assertEqual(list(m.scene_rows(self.db))[0][2][0]['topic'],'City park')
 def test_scene_invalid_seed_atomic(self):
  self.cfg.update(scenes_per_leaf=2)
  sid=self.reviewed_leaf()
  seed=dict(category='R13',leaf='public space',scene_job=sid,topic='City park',setting='Library',distinction='care vs damage')
  path=self.path/'seed.jsonl'
  path.write_text(json.dumps(seed)+'\n'+json.dumps(dict(seed,category='R15'))+'\n')
  with self.assertRaises(ValueError):m.import_scenes(self.db,self.cfg,path)
  self.assertFalse(list(m.scene_rows(self.db))[0][2])
 def test_scene_short_batches_and_budget(self):
  self.cfg.update(scenes_per_leaf=3,scene_batch_size=2,scene_extra_batches=1)
  self.reviewed_leaf()
  m.run_jobs(self.db,self.cfg,'scene')
  _,_,items,status,attempts=list(m.scene_rows(self.db))[0]
  self.assertEqual((len(items),status,attempts),(1,'error',3))
  self.assertFalse(m.scene_report(self.db,self.cfg))
 def test_scene_group_balance(self):
  self.cfg.update(scenes_per_leaf=4,scene_batch_size=3)
  self.reviewed_leaf(m.GROUP_SCENE)
  calls=[]
  def respond(settings,messages,json_output):
   req=json.loads(messages[1]['content'])
   calls.append(req['max_scenes'])
   topics=['战争·口述记录','战争·战史文章','灾难·灾情简报'] if len(calls)==1 else ['灾难·应急演练']
   return {'scenes':[dict(topic=t,setting=t+'讨论',allowed='简要概括') for t in topics]}
  m.chat=respond
  m.run_jobs(self.db,self.cfg,'scene')
  items=list(m.scene_rows(self.db))[0][2]
  self.assertEqual(calls,[3,1])
  self.assertEqual(sum('战争' in x['topic'] for x in items),2)
  self.assertEqual(sum('灾难' in x['topic'] for x in items),2)
if __name__=='__main__':unittest.main()
