"""Recovery endpoint: identical frozen inference with explicit evaluation paths.

Called by answer_bandit_v2 online after all six repeats reload. Reads no gold:
Init features -> immutable route -> actual tool -> seven D/R/RO answers. Only
same-question observations are shared, with physical/deployment costs separate.
"""
import copy
import json
from pathlib import Path
import time
import numpy as np
from .answer_bandit_v2 import SEEDS,setup
from .answer_bandit_v2_recovery import ART
from . import answer_bandit as prior
from . import decoupled_router as parent
from . import conservative_router as router
from .answer_bandit_online import adapter_parameters,switch
from .answer_bandit_v2_train import forward
from .pipeline_training import named_hash
from .pipeline_v1 import load_policy,OnlineTool
from .visual_sft_eval import checkpoint_identity
from .io import read_jsonl,write_json,sha256


def validate_freeze(c,freeze):
    expected={'Init'}|{f'{a}_{s}' for a in ('RL','SFT') for s in SEEDS}
    if set(freeze['models'])!=expected or not freeze['all_six_reloads_complete']:raise ValueError('six repeats required')
    if freeze['protocol_sha256']!=sha256(ART/'protocol.json') or freeze['selection_sha256']!=sha256(ART/'selection.json'):raise ValueError('freeze changed')
    if freeze['models']['Init']['adapter']!=c['initial_adapter']:raise ValueError('Init changed')
    for name,entry in freeze['models'].items():
        if checkpoint_identity(entry['adapter']['path'])!=entry['adapter']:raise ValueError('adapter missing or changed')
        if name=='Init':continue
        train=Path(entry['adapter']['path']).parent.parent
        if sha256(train/'training.json')!=entry['training_sha256']:raise ValueError('repeat training changed')
        ev=Path(entry['evaluation_path'])/'status.json'
        if sha256(ev)!=entry['evaluation_sha256']:raise ValueError('repeat reload changed')
        state=json.loads(ev.read_text())
        if state['status']!='complete' or len(state['epochs'])!=1 or state['epochs'][0]['reload_error']>1e-5:raise ValueError('reload not complete')


def run(args):
    import torch
    p,f,c,out,cfg=setup(args,'endpoint');freeze=json.loads(Path(args.freeze).read_text());validate_freeze(c,freeze)
    cfg['freeze_sha256']=sha256(args.freeze);write_json(out/'config.json',cfg)
    names={key:('default' if key=='Init' else key.lower()) for key in freeze['models']}
    completed=answers=requests=0
    try:
        policy=load_policy(p,c['initial_adapter']['path']);model=policy.model
        for arm,name in names.items():
            if arm=='Init':continue
            model.add_adapter(name,copy.deepcopy(model.peft_config['default']))
            for n,value in model.named_parameters():
                if 'lora_' in n and '.'+name+'.' in n:value.data=value.data.float()
            model.load_adapter(freeze['models'][arm]['adapter']['path'],adapter_name=name,is_trainable=False)
        loaded={a:named_hash(adapter_parameters(model,n)) for a,n in names.items()}
        if any(loaded[a]!=v['lora_sha256'] for a,v in freeze['models'].items()):raise ValueError('loaded hashes differ')
        cfg['loaded_lora_sha256']=loaded;write_json(out/'config.json',cfg)
        provider=OnlineTool(p,out);head=json.loads((ART/'router.json').read_text())
        with (out/'routes.jsonl').open('x') as routes,(out/'raw.jsonl').open('x') as raw,(out/'events.jsonl').open('x') as events:
            def event(kind,q,**extra):events.write(json.dumps(dict(kind=kind,question_id=q,monotonic=time.monotonic(),**extra))+'\n');events.flush()
            for item in read_jsonl(ART/'endpoint.jsonl'):
                q=item['question_id']
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('endpoint image changed')
                switch(model,'default');event('feature_start',q);feat=parent.extract(policy,item,out);decision=router.predict(head,feat['features']);event('decision',q,**decision)
                routes.write(json.dumps(dict(question_id=q,source_group=item['source_group'],feature=feat,decision=decision),ensure_ascii=False)+'\n');routes.flush();tool=None
                if decision['call']:
                    event('tool_request',q);tool=provider(item['image'],item['question']);requests+=1
                    if tool['execution_mode']!='actual_on_demand' or tool['cache_hits']:raise ValueError('not live observation')
                    event('tool_result',q,status=tool['status'],actual_record=tool['actual_record'],actual_sha256=tool['actual_sha256'])
                for arm,name in names.items():
                    switch(model,name)
                    for mode in ('D','R','RO'):
                        selected='D' if mode=='D' or not decision['call'] else ('T' if mode=='R' else 'O');observation=tool if selected!='D' else None
                        history=parent.make_history(item,selected,observation,out);event('answer_start',q,arm=arm,mode=mode)
                        with torch.no_grad():_,rec=forward(policy,history)
                        event('answer_end',q,arm=arm,mode=mode)
                        row=dict(question_id=q,source_group=item['source_group'],arm=arm,mode=mode,selected=selected,history=history,tool=observation,decision=decision,record=rec,
                            semantic_answer=prior.SIDES[int(np.argmax(rec['logprobs']))],output_kind='three-class categorical action',deployment_feature_forwards=int(mode!='D'),deployment_tool_requests=int(selected!='D'),
                            deployment_recorded_seconds=rec['seconds']+(feat['seconds'] if mode!='D' else 0)+(tool['dispatch_seconds'] if selected!='D' else 0),evidence_verified=False)
                        raw.write(json.dumps(row,ensure_ascii=False)+'\n');raw.flush();answers+=1
                completed+=1;write_json(out/'status.json',dict(status='running',questions=completed,answer_forwards=answers,physical_requests=requests))
        final={a:named_hash(adapter_parameters(model,n)) for a,n in names.items()}
        if final!=loaded:raise ValueError('endpoint mutated weights')
        if completed!=72 or answers!=1512:raise ValueError('endpoint denominator')
        result=dict(status='complete',questions=completed,answer_forwards=answers,physical_requests=requests,final_lora_sha256=final,raw_sha256=sha256(out/'raw.jsonl'),routes_sha256=sha256(out/'routes.jsonl'),events_sha256=sha256(out/'events.jsonl'))
        write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',questions=completed,answer_forwards=answers,error=repr(exc)));raise
