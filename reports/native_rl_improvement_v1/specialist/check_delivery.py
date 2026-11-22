"""Independently verify specialist actions, expected rewards and public dispatch against full prior records."""
from pathlib import Path
from collections import Counter
import json,math,hashlib,sys
p=Path('reports/native_answer_rl_v1')
r=Path(sys.argv[1])
read=lambda f:json.loads(f.read_text())
rows=lambda f:list(map(json.loads,f.read_text().splitlines()))
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
seeds=(20261120,20261121,20261122)
cfg=read(r/'protocol.json')
assert digest(Path('scripts/native_four_choice_rl.py'))==cfg['runner_sha256']
g={q['id']:q for q in rows(Path('data/annotations/native_official_v3/val_gold.jsonl'))}
t={q['id']:q for q in rows(Path('data/annotations/native_final_review_v2/train_gold.jsonl')) if q['n']==4}
assert len(g)==556 and len(t)==674 and not t.keys() & g.keys()
metrics=read(r/'metrics.json')
audit={'seeds':{},'ensemble':{}}
for seed in seeds:
 order=None
 audit['seeds'][seed]={}
 for arm in ('RL','CE'):
  d=r/f'{arm}_{seed}';info=read(d/'train.json')
  assert info['initial_sha256']==read(p/'audit.json')['models'][f'SFT_{seed}']['sha256']
  assert digest(d/'adapter/adapter_model.safetensors')==info['weights_sha256']!=info['initial_sha256']
  trace=rows(d/'trajectory.jsonl');ids=[x['id'] for x in trace]
  assert len(ids)==len(set(ids))==674 and set(ids)==t.keys()
  if order is not None:assert ids==order
  order=ids
  for i,x in enumerate(trace):
   assert x['step']==i//4+1
   y='ABCD'.index(t[x['id']]['answer'])
   v=x['logits'];z=max(v)
   logp=v[y]-z-math.log(sum(math.exp(a-z) for a in v))
   prob=math.exp(logp)
   assert x['target']==y and abs(x['expected_reward']-prob)<1e-6
   assert abs(x['loss']-(-prob if arm=='RL' else -logp))<1e-5
  steps=rows(d/'steps.jsonl')
  assert len(steps)==169 and all(x['step']==i and x['samples']==min(i*4,674) and math.isfinite(x['norm']) for i,x in enumerate(steps,1))
  preds=rows(d/'predictions.jsonl')
  base=rows(p/f'SFT_{seed}.jsonl')
  assert len(preds)==len({x['id'] for x in preds})==556
  changed=Counter()
  for a,b in zip(preds,base,strict=True):
   q=g[a['id']]
   assert a['id']==b['id'] and q['n']==len(a['logits']) and a['prediction']=='ABCD'[a['logits'].index(max(a['logits']))]
   assert a['specialist']==(q['n']==4)
   if not a['specialist']:assert a['logits']==b['logits']
   changed[q['family']]+=a['prediction']==q['answer']
  assert dict(changed)==read(d/'score.json')['by_family_correct']
  assert sum(changed.values())==metrics['counts'][str(seed)]['new_'+arm.lower()]
  audit['seeds'][seed][arm]=dict(family_correct=changed,training=info,trajectory_sha256=digest(d/'trajectory.jsonl'),
       predictions_sha256=digest(d/'predictions.jsonl'),adapter_path=str((d/'adapter').resolve()))
for arm in ('SFT','RL'):
 streams=[rows(p/f'{arm}_{seed}.jsonl') for seed in seeds]
 correct=0
 for triple in zip(*streams,strict=True):
  assert len({q['id'] for q in triple})==1
  vals=[sum(col) for col in zip(*(q['logits'] for q in triple),strict=True)]
  correct+='ABCD'[vals.index(max(vals))]==g[triple[0]['id']]['answer']
 audit['ensemble'][arm]=correct
(r/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
