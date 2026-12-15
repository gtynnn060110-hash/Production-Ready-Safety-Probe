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
if __name__=='__main__':unittest.main()
