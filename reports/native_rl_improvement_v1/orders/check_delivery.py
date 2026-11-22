"""Verify raw reordered option semantics, immutable original predictions and full paired counts."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
run=Path(__file__).resolve().parent
prior=Path('reports/native_answer_rl_v1')
rows=lambda p:list(map(json.loads,p.read_text().splitlines()))
read=lambda p:json.loads(p.read_text())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
val=Path('data/annotations/native_official_v3')
inputs=rows(val/'val_inputs.jsonl')
gold=rows(val/'val_gold.jsonl')
summary={}
for arm in ('RL','SFT'):
 for seed in (20261120,20261121,20261122):
  name=f'{arm}_{seed}'; folder=run/name; old=rows(prior/(name+'.jsonl'))
  assert digest(prior/(name+'.jsonl'))==read(prior/'audit.json')['models'][name]['predictions_sha256']
  groups=defaultdict(list)
  for x in rows(folder/'rotations.jsonl'):groups[x['id']].append(x)
  assert len(groups)==556 and sum(map(len,groups.values()))==1392
  correct=circular=fixed=broken=0
  for x,g,b,result in zip(inputs,gold,old,rows(folder/'predictions.jsonl'),strict=True):
   key=x['id'];assert key==g['id']==result['id']==b['id']
   opts=[s[1:] for s in x['options']];assert len(opts)==len(set(opts))==g['n']
   logs=[[] for _ in opts];good=True
   for shift,raw in enumerate(groups[key]):
    assert raw['shift']==shift
    if shift==0:assert raw['logits']==b['logits']
    displayed=[t[1:] for t in raw['options']]
    assert displayed==opts[shift:]+opts[:shift]
    assert raw['prediction']=='ABCD'[raw['logits'].index(max(raw['logits']))]
    good &= displayed['ABCD'.index(raw['prediction'])]==opts['ABCD'.index(g['answer'])]
    for text,v in zip(displayed,raw['logits'],strict=True):logs[opts.index(text)].append(v)
   assert all(len(v)==len(opts) for v in logs)
   scores=[sum(v)/len(v) for v in logs]
   assert scores==result['logits'] and result['prediction']=='ABCD'[scores.index(max(scores))]
   ok=result['prediction']==g['answer'];was=b['prediction']==g['answer']
   correct+=ok;circular+=good;fixed+=ok and not was;broken+=was and not ok
  official=read(folder/'scores.json')
  assert (correct,circular)==(official['pooled']['correct'],official['circular']['correct'])
  summary[name]=dict(correct=correct,circular=circular,fixed=fixed,broken=broken,rotations_sha256=digest(folder/'rotations.jsonl'))
(run/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
