"""Actual hidden-residual routing and residual-only policy-gradient smoke.

Usage: python -m mirrorframe.hidden_router_run smoke|reload|evaluate|live
--output RUN [--smoke-run RUN]. Uses one GPU for answer generation, CPU for
separate-process head reload. Gold is read only after sampled answers finish.
"""
import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from .hidden_router import ART,SEED,protocol,predict,unit_hidden
COST=.005
from . import decoupled_router as parent
from .io import read_jsonl,write_json,sha256
from .pipeline_v1 import available_gpu,load_policy,FORCED_PREFIX,OnlineTool
from .pipeline_resources import Replay
from .pipeline_training import named_hash
from .visual_training import claim_gpu
from .trajectory_dialogue import parse_action


def hidden(row):
    feature=row['feature']
    if sha256(feature['hidden_path'])!=feature['hidden_sha256']:raise ValueError('hidden changed')
    return np.load(feature['hidden_path'])


def reinforce(head,rows,labels):
    """Update only residual weights; confidence anchor and answer stay frozen."""
    if head['representation']=='none':raise ValueError('no residual selected')
    residual=head['residual'];grad=np.zeros(len(residual['weight'])+1);records=[]
    if len(rows)%2:raise ValueError('incomplete sample pair')
    for i in range(0,len(rows),2):
        pair=rows[i:i+2]
        if pair[0]['question_id']!=pair[1]['question_id']:raise ValueError('sample order')
        rewards=[float(r['semantic_answer']==labels[r['question_id']])-COST*int(r['selected']=='T') for r in pair]
        for j,r in enumerate(pair):
            h=hidden(r);prob=predict(head,r['feature']['features'],h)['probability'];action=int(r['selected']=='T');advantage=rewards[j]-rewards[1-j]
            vector=unit_hidden(h) if head['representation']=='full' else np.asarray(r['feature']['features'])[:32]
            z=(vector-residual['mean'])/residual['scale']
            grad-=advantage*(action-prob)*np.r_[z,1.]/(.1*len(rows))
            records.append(dict(question_id=r['question_id'],sample=j,action=action,probability=prob,log_probability=math.log(prob if action else 1-prob),reward=rewards[j],advantage=advantage))
    norm=float(np.linalg.norm(grad));theta=np.r_[residual['weight'],residual['bias']]-.005*grad/max(1.,norm)
    result=dict(head,residual=dict(residual,weight=theta[:-1].tolist(),bias=float(theta[-1])))
    return result,dict(records=records,gradient=grad.tolist(),gradient_norm=norm,lr=.005,parameter_l1_change=float(np.abs(theta-np.r_[residual['weight'],residual['bias']]).sum()),
        accuracy_disagreement_pairs=sum((rows[i]['semantic_answer']==labels[rows[i]['question_id']])!=(rows[i+1]['semantic_answer']==labels[rows[i+1]['question_id']]) for i in range(0,len(rows),2)),
        formula='residual logits=(frozen_anchor+residual-threshold)/.1; leave-one-out REINFORCE, clip1, SGD .005; answer and anchor frozen')


def reload(smoke_run,output):
    p,_,_=protocol();source=Path(smoke_run).resolve();out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    status=json.loads((source/'status.json').read_text())
    if status['status']!='complete' or sha256(source/'raw.jsonl')!=status['raw_sha256']:raise ValueError('smoke incomplete')
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};head=json.loads((ART/'heads/Router.json').read_text());rows=read_jsonl(source/'raw.jsonl')
    computed,update=reinforce(head,rows,labels);saved=json.loads((source/'sampled_head.json').read_text())
    if computed!=saved or update!=json.loads((source/'update.json').read_text()):raise ValueError('reload/update mismatch')
    expected=json.loads((source/'reload_expected.json').read_text());actual=[predict(saved,r['feature']['features'],hidden(r)) for r in rows]
    if actual!=expected or update['parameter_l1_change']<=0:raise ValueError('ineffective update/reload')
    result=dict(status='complete',host=os.uname().nodename,pid=os.getpid(),source=str(source),saved_head_sha256=sha256(source/'sampled_head.json'),predictions_exact=True,parameter_l1_change=update['parameter_l1_change'],evidence_verified=False)
    write_json(out/'status.json',result);return result


def run(output,action):
    p,f,c=protocol();training=json.loads((ART/'training.json').read_text())
    heads={a:json.loads((ART/'heads'/(a+'.json')).read_text()) for a in ('Init','Router','Matched','Shuffle')}
    for a in heads:
        if sha256(ART/'heads'/(a+'.json'))!=training['head_sha256'][a]:raise ValueError('head changed')
    gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    from .provenance import snapshot
    cfg=dict(action=action,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,protocol_sha256=sha256(ART/'protocol.json'),training_sha256=sha256(ART/'training.json'),head_sha256=training['head_sha256'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']),resume_supported=False)
    write_json(out/'config.json',cfg);count=0;rng=np.random.default_rng(SEED)
    try:
        policy=load_policy(p,f['answer_adapter']['path']);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if actual!=f['answer_lora_sha256']:raise ValueError('answer model changed')
        cfg['loaded_lora_sha256']=actual;write_json(out/'config.json',cfg)
        items=read_jsonl(ART/(action+'.jsonl')) if action in ('smoke','live') else read_jsonl(ART/'held.jsonl')+read_jsonl(ART/'calibration.jsonl')
        provider=OnlineTool(p,out) if action=='live' else Replay(p)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed')
                feat=parent.extract(policy,item,out);scores={a:predict(h,feat['features'],np.load(feat['hidden_path'])) for a,h in heads.items()};cached=None
                modes=('SAMPLE0','SAMPLE1') if action=='smoke' else ('D','ROUTER') if action=='live' else ('D','T','O','INIT','ROUTER','MATCHED','SHUFFLE','ROUTER_O')
                for mode in modes:
                    sample=None;selected=mode
                    if action=='smoke':
                        prob=scores['Router']['probability'];u=float(rng.random());call=u<prob;selected='T' if call else 'D'
                        sample=dict(uniform=u,action=int(call),probability=prob,log_probability=math.log(prob if call else 1-prob))
                    elif mode in ('INIT','ROUTER','MATCHED','SHUFFLE','ROUTER_O'):
                        arm={'INIT':'Init','ROUTER':'Router','ROUTER_O':'Router','MATCHED':'Matched','SHUFFLE':'Shuffle'}[mode]
                        selected=('O' if mode=='ROUTER_O' else 'T') if scores[arm]['call'] else 'D'
                    tool=None
                    if selected!='D':
                        if action=='live':tool=provider(item['image'],item['question'])
                        else:
                            if cached is None:cached=provider(item['image'],item['question'])
                            tool=cached
                    history=parent.make_history(item,selected,tool,out);raw=policy.generate(history,256,FORCED_PREFIX);parsed,error=parse_action(raw['text'])
                    row=dict(question_id=item['question_id'],pair_id=item['pair_id'],cohort=item['cohort'],mode=mode,selected=selected,sample=sample,feature=feat,scores=scores,history=history,raw=raw,tool=tool,
                        semantic_answer=parsed.get('semantic_answer') if parsed else None,reason=error,evidence_verified=False)
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1;write_json(out/'status.json',dict(status='running',completed=count,total=len(items)*len(modes)))
        if action=='smoke':
            labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};rows=read_jsonl(out/'raw.jsonl');updated,info=reinforce(heads['Router'],rows,labels)
            if info['parameter_l1_change']<=0:raise ValueError('no sampled update')
            write_json(out/'sampled_head.json',updated);write_json(out/'update.json',info);write_json(out/'reload_expected.json',[predict(updated,r['feature']['features'],hidden(r)) for r in rows])
        final=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if final!=actual:raise ValueError('answer mutated')
        result=dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),final_lora_sha256=final,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['smoke','reload','evaluate','live']);parser.add_argument('--output',required=True);parser.add_argument('--smoke-run');args=parser.parse_args()
    if args.action=='reload' and not args.smoke_run:parser.error('--smoke-run required')
    print(json.dumps(reload(args.smoke_run,args.output) if args.action=='reload' else run(args.output,args.action),ensure_ascii=False))
