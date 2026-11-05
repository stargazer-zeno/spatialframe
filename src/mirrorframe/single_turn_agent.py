"""Matched compact-V3 action learning and real dynamic evaluation.

Usage: python -m mirrorframe.single_turn_agent prepare|train|evaluate|live
--output RUN [--arm Control|Agent --smoke --checkpoint ADAPTER]. Reads frozen
teacher slots; writes real updates, saved-weight checks and public-only rollouts.
"""
import argparse
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from PIL import Image
from .io import read_jsonl, write_json, write_jsonl, sha256
from .single_turn_teacher import ART as TEACHER, frozen as teacher_frozen, decision_history
from .pipeline_resources import ROOT, ART as INPUTS, Replay
from .pipeline_v1 import available_gpu, load_policy, FORCED_PREFIX, OnlineTool
from .pipeline_training import load_trainable, named_hash, saved_hash
from .trajectory_dialogue import masked_batch, parse_action
from .relational_tool_probe import history as final_history
from .relational_grounding import canvas
from .visual_training import claim_gpu
from .visual_sft_eval import checkpoint_identity

ART=ROOT/'artifacts/single_turn_agent_v1'
SEED=20261106
MODES=('DIRECT','FIXED','DYNAMIC')


def schedule(step,total):
    """Positive final update: four-step warmup, then linear decay to 10%."""
    if not 1<=step<=total:raise ValueError('step outside schedule')
    return min(step/4,1.) if step<=4 else 1.-.9*(step-4)/max(1,total-4)


def validate_pair(a,b):
    if len(a)!=530 or len(b)!=530:raise ValueError('teacher slot count')
    for x,y in zip(a,b):
        if {k:v for k,v in x.items() if k!='target'}!={k:v for k,v in y.items() if k!='target'}:raise ValueError('unmatched slots')
        if (x['target']!=y['target'])!=(x['call'] and x['task']=='decision'):raise ValueError('target difference')
        if x['split'] not in ('old_train','new_train') or x['weight']!=int(x['active']):raise ValueError('leak/mask')


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('already frozen')
    p,_=teacher_frozen();a=read_jsonl(TEACHER/'dataset/Control.jsonl');b=read_jsonl(TEACHER/'dataset/Agent.jsonl');validate_pair(a,b)
    manifest=json.loads((TEACHER/'dataset/manifest.json').read_text())
    if not manifest['training_gate']:raise ValueError('no positive opportunity')
    for arm in ('Control','Agent'):
        if sha256(TEACHER/'dataset'/f'{arm}.jsonl')!=manifest['datasets'][arm]:raise ValueError('teacher changed')
    items=read_jsonl(INPUTS/'inputs.jsonl');calib=[r for r in items if r['split']=='calibration']
    train=read_jsonl(TEACHER/'selection.jsonl');ops=read_jsonl(TEACHER/'dataset/opportunities.jsonl')
    calls={r['question_id'] for r in ops if r['call']}
    live=[r for r in train if r['question_id'] in calls]
    live+=random.Random(SEED).sample([r for r in train if r['question_id'] not in calls],13)
    if len(calib)!=106 or len(live)!=16:raise ValueError('evaluation count')
    for key in ('pair_id','image_sha256','source_group'):
        if {r[key] for r in train}&{r[key] for r in calib}:raise ValueError('calibration leakage')
    ART.mkdir(exist_ok=True);write_jsonl(ART/'calibration.jsonl',calib);write_jsonl(ART/'live.jsonl',live)
    order=list(range(530));random.Random(SEED).shuffle(order)
    write_json(ART/'order.json',order)
    files={str(TEACHER/'dataset'/f'{arm}.jsonl'):manifest['datasets'][arm] for arm in ('Control','Agent')}
    files.update({str(ART/name):sha256(ART/name) for name in ('calibration.jsonl','live.jsonl','order.json')})
    sources=('single_turn_agent.py','single_turn_teacher.py','pipeline_training.py','pipeline_v1.py','trajectory_dialogue.py','relational_tool_probe.py','relational_grounding.py')
    write_json(ART/'protocol.json',dict(version='single_turn_agent_v1',seed=SEED,files=files,
        sources={n:sha256(ROOT/'src/mirrorframe'/n) for n in sources},
        teacher_protocol_sha256=sha256(TEACHER/'protocol.json'),initial_adapter=p['initial_adapter'],
        training=dict(epochs=1,slots=530,updates=67,accumulation=8,learning_rate=5e-5,weight_decay=.01,
            betas=[.9,.999],eps=1e-8,clip_norm=1.,schedule='warmup4 then linear decay to 10%; all67updates positive; final2slots divide by2',
            order='same seeded permutation of existing 530 slots; no added positive replication',smoke='8 slots including positive/negative/masked; disposable independent V640 initialization'),
        evaluation=dict(calibration=106,models=['V640','Control','Agent'],modes=MODES,
            protocol='same decision prompt; DIRECT forced answer prefix, DYNAMIC unforced32 then compact final answer if locate; total256generatedtokens; FIXED compact final forced answer prefix',
            live='16 train questions: all3 visual positives +13 seeded others; real on-demand FIXED and DYNAMIC; functional/exposed, not generalization',
            acceptance='Agent calibration DYNAMIC pair count strictly above own DIRECT and Control DYNAMIC, question count no lower than either; >=1 actual autonomous online call with successful backend. Development only; sampling/update RL entry checks remain separate',
            stop='final checkpoint only, no calibration selection or retry/retraining'),evidence_verified=False))
    return dict(status='frozen',sha256=sha256(ART/'protocol.json'))


def protocol():
    p,_=teacher_frozen();f=json.loads((ART/'protocol.json').read_text())
    for name,digest in f['files'].items():
        if sha256(name)!=digest:raise ValueError('changed '+name)
    for name,digest in f['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/name)!=digest:raise ValueError('source changed '+name)
    return p,f


def setup(out,p,f,action):
    out=Path(out).resolve();gpu=claim_gpu(available_gpu());out.mkdir(parents=True,exist_ok=False)
    from .provenance import snapshot
    cfg=dict(action=action,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,command=__import__('sys').argv,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protocol_sha256=sha256(ART/'protocol.json'),provenance=snapshot(out,p['model']),resume_supported=False)
    write_json(out/'config.json',cfg);return out,cfg


def train(output,arm,smoke=False):
    import torch
    p,f=protocol();out,cfg=setup(output,p,f,'train');cfg.update(arm=arm,smoke=smoke)
    try:
        rows=read_jsonl(TEACHER/'dataset'/f'{arm}.jsonl')
        if smoke:
            selected=[next(r for r in rows if r['task']=='decision' and r['call']),next(r for r in rows if r['task']=='decision' and r['active'] and not r['call']),next(r for r in rows if not r['active'])]
            rows=selected+[r for r in rows if r['task']=='tool_answer'][:5]
        else:rows=[rows[i] for i in json.loads((ART/'order.json').read_text())]
        write_jsonl(out/'examples.jsonl',rows);write_json(out/'config.json',cfg)
        p=dict(p,seed=SEED);model,processor,named=load_trainable(p,False);model.train();model.config.use_cache=False
        initial={n:v.detach().float().cpu().clone() for n,v in named.items()};initial_hash=named_hash(named)
        write_json(out/'initialization.json',dict(initial_trainable_sha256=initial_hash,parameter_order=list(named),initial_adapter=p['initial_adapter']))
        optimizer=torch.optim.AdamW(named.values(),lr=5e-5,weight_decay=.01,betas=(.9,.999),eps=1e-8)
        optimizer.zero_grad(set_to_none=True);started=time.perf_counter();updates=effective=0
        torch.cuda.reset_peak_memory_stats()
        with (out/'steps.jsonl').open('x') as stream:
            for offset in range(0,len(rows),8):
                group=rows[offset:offset+8];loss_sum=0;tokens=visual=0
                for row in group:
                    batch,mask=masked_batch(processor,row['history'],row['target'])
                    if batch['input_ids'].shape[1]>8192:raise ValueError('context too long')
                    if row['active']:
                        batch=batch.to(model.device);loss=model(**batch).loss
                        if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                        (loss/len(group)).backward();loss_sum+=float(loss.detach());tokens+=mask['supervised_tokens']
                        visual+=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2)
                updates+=1;lr=5e-5*schedule(updates,67)
                for opt in optimizer.param_groups:opt['lr']=lr
                norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True))
                optimizer.step();optimizer.zero_grad(set_to_none=True);effective+=int(norm>0 and lr>0)
                rec=dict(update=updates,offset=offset,slots=len(group),active=sum(r['active'] for r in group),loss=loss_sum/len(group),lr=lr,gradient_norm=norm,supervised_tokens=tokens,visual_tokens=visual,seconds=time.perf_counter()-started)
                stream.write(json.dumps(rec)+'\n');stream.flush();write_json(out/'status.json',dict(status='training',**rec))
        torch.cuda.synchronize();final=named_hash(named);delta=sum(float((v.detach().float().cpu()-initial[n]).abs().sum()) for n,v in named.items())
        if final==initial_hash or delta<=0 or effective!=updates:raise ValueError('ineffective training')
        model.save_pretrained(out/'adapter');processor.save_pretrained(out/'adapter')
        serialized=saved_hash(out/'adapter/adapter_model.safetensors',list(named))
        if serialized!=final:raise ValueError('saved weights mismatch')
        result=dict(status='complete',smoke=smoke,arm=arm,updates=updates,effective_updates=effective,initial_trainable_sha256=initial_hash,final_trainable_sha256=final,parameter_l1_change=delta,seconds=time.perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),adapter=checkpoint_identity(out/'adapter'),examples_sha256=sha256(out/'examples.jsonl'),steps_sha256=sha256(out/'steps.jsonl'),evidence_verified=False)
        write_json(out/'training.json',result);write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',error=repr(exc)));raise


def reload_smoke(output,checkpoint):
    """Fresh model load from the disposable smoke adapter, with real generation."""
    p,f=protocol();out,cfg=setup(output,p,f,'reload');parent=Path(checkpoint).parent
    policy=load_policy(p,checkpoint)
    actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
    if actual!=json.loads((parent/'training.json').read_text())['final_trainable_sha256']:raise ValueError('reload mismatch')
    rows=read_jsonl(parent/'examples.jsonl');records=[]
    for row in rows:records.append(dict(question_id=row['question_id'],history=row['history'],raw=policy.generate(row['history'],32)))
    write_jsonl(out/'raw.jsonl',records)
    write_json(out/'status.json',dict(status='complete',loaded_lora_sha256=actual,records=len(records),raw_sha256=sha256(out/'raw.jsonl')))


def rollout(policy,item,mode,provider,out):
    """One actual decision; compact final view is public, never a gold lookup."""
    if mode not in MODES:raise ValueError('mode')
    turns=[];tool=None;action=None;pred=None;reason=None
    if mode!='FIXED':
        h=decision_history(item);raw=policy.generate(h,32 if mode=='DYNAMIC' else 256,'' if mode=='DYNAMIC' else FORCED_PREFIX)
        turns.append(dict(kind='decision' if mode=='DYNAMIC' else 'answer',history=h,raw=raw));action,reason=parse_action(raw['text'])
        if action:pred=action.get('semantic_answer')
    if mode=='FIXED' or action==dict(action='locate'):
        tool=provider(item['image'],item['question']);view=None
        if tool['status']=='ok':
            if sha256(tool['view_path'])!=tool['view_sha256']:raise ValueError('tool image changed')
            dest=Path(out)/'views'/(item['question_id']+'_'+mode+'.png');dest.parent.mkdir(exist_ok=True)
            with Image.open(tool['view_path']) as im:canvas(im).save(dest)
            view=str(dest)
        h=final_history(item,'V3',view,tool['status']);budget=256-sum(t['raw']['generated_tokens'] for t in turns)
        raw=policy.generate(h,budget,FORCED_PREFIX);turns.append(dict(kind='tool_answer',history=h,raw=raw))
        parsed,reason=parse_action(raw['text']);pred=parsed.get('semantic_answer') if parsed else None
    return dict(mode=mode,turns=turns,action=action,semantic_answer=pred,reason=reason,tool=tool,tool_requests=int(tool is not None),evidence_verified=False)


def evaluate(output,checkpoint=None,live=False):
    p,f=protocol();out,cfg=setup(output,p,f,'live' if live else 'evaluate');checkpoint=checkpoint or p['initial_adapter']['path']
    cfg['checkpoint']=checkpoint_identity(checkpoint);write_json(out/'config.json',cfg);count=0
    try:
        policy=load_policy(p,checkpoint);loaded=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        expected=p['initial_trainable_sha256'] if checkpoint==p['initial_adapter']['path'] else json.loads((Path(checkpoint).parent/'training.json').read_text())['final_trainable_sha256']
        if loaded!=expected:raise ValueError('real reload differs')
        cfg['loaded_lora_sha256']=loaded;write_json(out/'config.json',cfg)
        items=read_jsonl(ART/('live.jsonl' if live else 'calibration.jsonl'));provider=OnlineTool(p,out) if live else Replay(p)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed')
                for mode in (('FIXED','DYNAMIC') if live else MODES):
                    record=rollout(policy,item,mode,provider,out);record.update(question_id=item['question_id'],pair_id=item['pair_id'])
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=len(items)*(2 if live else 3)))
        result=dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','train','evaluate','live','reload']);parser.add_argument('--output');parser.add_argument('--arm',choices=['Control','Agent']);parser.add_argument('--smoke',action='store_true');parser.add_argument('--checkpoint');a=parser.parse_args()
    if a.action=='train' and (not a.output or not a.arm):parser.error('train requires output/arm')
    result=prepare() if a.action=='prepare' else train(a.output,a.arm,a.smoke) if a.action=='train' else reload_smoke(a.output,a.checkpoint) if a.action=='reload' else evaluate(a.output,a.checkpoint,a.action=='live')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
