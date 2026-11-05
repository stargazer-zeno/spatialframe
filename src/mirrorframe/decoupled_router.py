"""Frozen-answer contextual router: public features and counterfactual records.

Usage: python -m mirrorframe.decoupled_router prepare|collect|evaluate|live
--output RUN [--smoke]. Uses one free GPU; never reads gold during generation.
The answer LoRA remains frozen. Offline router fitting lives in router_head.py.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from PIL import Image
from .io import read_jsonl,write_json,write_jsonl,sha256
from .single_turn_agent import protocol as parent_protocol
from .single_turn_teacher import ART as TEACHER,decision_history
from .pipeline_resources import ROOT,ART as INPUTS,Replay
from .pipeline_v1 import available_gpu,load_policy,FORCED_PREFIX,OnlineTool
from .pipeline_training import named_hash
from .relational_tool_probe import sample_sources,history as final_history
from .relational_grounding import canvas
from .trajectory_dialogue import parse_action
from .visual_training import claim_gpu
from .visual_sft_eval import checkpoint_identity

ART=ROOT/'artifacts/decoupled_router_v1'
SEED=20261106
PARENT_RUN=ROOT/'artifacts/runs/20261105T154021Z_pengxingchen-91_single_turn_agent_v1'


def features_from_hidden(hidden,side_logits,log_normalizer,question,projection):
    """No labels/metadata/tool status: only the current public question/model state."""
    h=np.asarray(hidden,dtype=np.float64);h=h/max(float(np.linalg.norm(h)),1e-12)
    l=np.asarray(side_logits,dtype=np.float64);conditional=np.exp(l-l.max());conditional/=conditional.sum()
    mass=float(np.exp(l-log_normalizer).sum())
    entropy=float(-(conditional*np.log(np.maximum(conditional,1e-30))).sum())
    text_features=[float('画面' in question),float('其自身' in question or '身体' in question)]
    return np.concatenate([h@projection,conditional,[mass,entropy],text_features]).tolist()


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('already frozen')
    p,_=parent_protocol();adapter=PARENT_RUN/'train_Control/adapter';identity=checkpoint_identity(adapter)
    if identity!=json.loads((PARENT_RUN/'train_Control/training.json').read_text())['adapter']:raise ValueError('answer checkpoint changed')
    items=read_jsonl(INPUTS/'inputs.jsonl');labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    excluded={r['source_group'] for r in read_jsonl(TEACHER/'selection.jsonl')}
    fit=sample_sources(items,labels,excluded,64,SEED,'fit');excluded.update(r['source_group'] for r in fit)
    validation=sample_sources(items,labels,excluded,32,SEED+1,'validation');excluded.update(r['source_group'] for r in validation)
    smoke=sample_sources(items,labels,excluded,1,SEED+2,'smoke')
    calibration=[dict(r,cohort='calibration') for r in items if r['split']=='calibration']
    live=calibration[:16]  # Frozen order, no answer/call-dependent selection.
    cohorts=[fit,validation,smoke,calibration]
    for key in ('image_sha256','source_group','pair_id'):
        seen=set()
        for cohort in cohorts:
            new={r[key] for r in cohort}
            if new&seen:raise ValueError('cohort overlap')
            seen|=new
    ART.mkdir(exist_ok=True)
    for name,rows in [('fit',fit),('validation',validation),('smoke',smoke),('calibration',calibration),('live',live)]:write_jsonl(ART/(name+'.jsonl'),rows)
    projection=np.random.default_rng(SEED).normal(size=(2560,32))/np.sqrt(32)
    np.save(ART/'projection.npy',projection)
    provider=Replay(p);bindings=[]
    for item in fit+validation+smoke+calibration:
        if sha256(item['image'])!=item['image_sha256'] or not labels[item['question_id']]['accepted'] or labels[item['question_id']]['question_version']!=item['question_version']:raise ValueError('input changed')
        bindings.append(dict(question_id=item['question_id'],tool=provider(item['image'],item['question'])))
    write_jsonl(ART/'bindings.jsonl',bindings)
    sources=('decoupled_router.py','router_head.py','single_turn_teacher.py','relational_tool_probe.py','relational_grounding.py','pipeline_v1.py')
    write_json(ART/'protocol.json',dict(version='decoupled_router_v1',seed=SEED,
        files={n:sha256(ART/n) for n in ('fit.jsonl','validation.jsonl','smoke.jsonl','calibration.jsonl','live.jsonl','projection.npy','bindings.jsonl')},
        sources={n:sha256(ROOT/'src/mirrorframe'/n) for n in sources},answer_adapter=identity,
        answer_lora_sha256=json.loads((PARENT_RUN/'train_Control/training.json').read_text())['final_trainable_sha256'],
        answer_choice='previous Control checkpoint frozen prospectively; historical calibration exposure acknowledged',
        counts=dict(fit=512,validation=256,smoke=8,calibration=106,live=16),
        feature='39 dimensions: normalized last hidden2560 projected32 + conditional side probabilities3 + side mass1 + entropy1 + public question flags2; before answer token, no tool/gold/ID/paired answer',
        fit=dict(steps=400,lr=.01,regularization=.02,optimizer='Adam full-batch float64',objective='mean squared predicted gain vs int(T correct)-int(D correct), plus .02*sum(weight^2)',
                 initialization='all zero; both heads same features/order/optimizer; control labels shuffled by complete source pair with seed20261106',
                 normalization='fit-only mean/std, zero std floored1e-6',threshold=0.,temperature=.1,threshold_selection=False),
        validation='report only; no tuning, retry or checkpoint selection',
        calibration_modes=['D','T','O','ROUTER','SHUFFLE','ROUTER_O'],
        controls='all selected final answers use canonical D/T history+forced answer prefix; same head score for ROUTER/ROUTER_O, O availability matches V3',
        gate='calibration ROUTER correct strictly > D and SHUFFLE and ROUTER_O, paired count no lower than D/SHUFFLE, calls between1and95; >=1 online available autonomous call and exact selected-answer agreement with frozen replay on the online subset',
        rl_scope='no formal RL; if gate passes, separate frozen sampling/update/reload entry smoke required before claiming goal complete',
        evidence_verified=False,resume_supported=False))
    return dict(status='frozen',protocol_sha256=sha256(ART/'protocol.json'))


def protocol():
    p,_=parent_protocol();f=json.loads((ART/'protocol.json').read_text())
    for n,h in f['files'].items():
        if sha256(ART/n)!=h:raise ValueError('changed '+n)
    for n,h in f['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/n)!=h:raise ValueError('changed source '+n)
    return p,f


def extract(policy,item,out):
    import torch
    h=decision_history(item);batch=policy.batch(h,FORCED_PREFIX).to(policy.model.device)
    ids=[policy.processor.tokenizer.encode(s,add_special_tokens=False) for s in ('left','right','unknown')]
    if any(len(v)!=1 for v in ids):raise ValueError('side tokenization changed')
    policy.model.eval();torch.cuda.synchronize();tick=time.perf_counter()
    with torch.no_grad():result=policy.model(**batch,use_cache=False,output_hidden_states=True,logits_to_keep=1)
    torch.cuda.synchronize();seconds=time.perf_counter()-tick
    hidden=result.hidden_states[-1][0,-1].float().cpu().numpy();logits=result.logits[0,-1].float()
    if hidden.shape!=(2560,):raise ValueError('hidden shape')
    side=logits[[v[0] for v in ids]].cpu().tolist();normalizer=float(torch.logsumexp(logits,0))
    projection=np.load(ART/'projection.npy');x=features_from_hidden(hidden,side,normalizer,item['question'],projection)
    dest=Path(out)/'features'/(item['question_id']+'.npy');dest.parent.mkdir(exist_ok=True);np.save(dest,hidden)
    return dict(history=h,input_ids=batch['input_ids'][0].tolist(),forced_prefix=FORCED_PREFIX,side_token_ids=[v[0] for v in ids],side_logits=side,log_normalizer=normalizer,
        features=x,hidden_path=str(dest),hidden_sha256=sha256(dest),seconds=seconds,input_tokens=len(batch['input_ids'][0]),
        visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//policy.processor.image_processor.merge_size**2))


def make_history(item,condition,tool,out):
    if condition=='D':return decision_history(item)
    status=tool['status'];view=None
    if status=='ok':
        source=tool['view_path'] if condition=='T' else item['image']
        if condition=='T' and sha256(source)!=tool['view_sha256']:raise ValueError('tool view changed')
        dest=Path(out)/'views'/(item['question_id']+'_'+condition+'.png');dest.parent.mkdir(exist_ok=True)
        with Image.open(source) as im:canvas(im).save(dest)
        view=str(dest)
    return final_history(item,'V3',view,status)


def run(output,action,smoke=False):
    from .router_head import predict,load_head
    p,f=protocol();gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    from .provenance import snapshot
    cfg=dict(action=action,smoke=smoke,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,protocol_sha256=sha256(ART/'protocol.json'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']),resume_supported=False)
    write_json(out/'config.json',cfg);count=0
    try:
        if checkpoint_identity(f['answer_adapter']['path'])!=f['answer_adapter']:raise ValueError('answer adapter changed')
        policy=load_policy(p,f['answer_adapter']['path'])
        actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if actual!=f['answer_lora_sha256']:raise ValueError('answer weights mismatch')
        cfg['loaded_lora_sha256']=actual;write_json(out/'config.json',cfg)
        if smoke:items=read_jsonl(ART/'smoke.jsonl')
        elif action=='collect':items=read_jsonl(ART/'fit.jsonl')+read_jsonl(ART/'validation.jsonl')
        else:items=read_jsonl(ART/('live.jsonl' if action=='live' else 'calibration.jsonl'))
        provider=OnlineTool(p,out) if action=='live' else Replay(p)
        heads={arm:load_head(ART/'heads'/f'{arm}.json') for arm in ('Router','Shuffle')} if action!='collect' else {}
        cfg['head_sha256']={arm:sha256(ART/'heads'/f'{arm}.json') for arm in heads};write_json(out/'config.json',cfg)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed')
                feat=extract(policy,item,out);scores={arm:predict(head,feat['features']) for arm,head in heads.items()}
                if action=='live':modes=('D','ROUTER')
                elif action=='evaluate':modes=('D','T','O','ROUTER','SHUFFLE','ROUTER_O')
                else:modes=('D','T','O')
                # Each selected route performs an actual generation. No answer reuse.
                cached_tool=None
                for mode in modes:
                    selected=mode
                    if mode in ('ROUTER','SHUFFLE','ROUTER_O'):
                        score=scores['Shuffle' if mode=='SHUFFLE' else 'Router']
                        selected=('O' if mode=='ROUTER_O' else 'T') if score['call'] else 'D'
                    tool=None
                    if selected!='D':
                        if action=='live':tool=provider(item['image'],item['question'])
                        else:
                            if cached_tool is None:cached_tool=provider(item['image'],item['question'])
                            tool=cached_tool
                    h=make_history(item,selected,tool,out);raw=policy.generate(h,256,FORCED_PREFIX);parsed,error=parse_action(raw['text'])
                    record=dict(question_id=item['question_id'],pair_id=item['pair_id'],cohort=item['cohort'],mode=mode,selected=selected,
                        feature=feat,scores=scores,history=h,raw=raw,tool=tool,semantic_answer=parsed.get('semantic_answer') if parsed else None,reason=error,
                        evidence_verified=False)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=len(items)*len(modes)))
        final=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if final!=actual:raise ValueError('answer model mutated')
        result=dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),final_lora_sha256=final,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','collect','evaluate','live']);parser.add_argument('--output');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.action!='prepare' and not args.output:parser.error('--output required')
    print(json.dumps(prepare() if args.action=='prepare' else run(args.output,args.action,args.smoke),ensure_ascii=False))


if __name__=='__main__':main()
