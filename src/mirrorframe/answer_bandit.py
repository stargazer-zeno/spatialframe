"""Bounded tool-conditioned categorical-answer RL and matched SFT pilot.

Usage: python -m mirrorframe.answer_bandit prepare|train|reload|evaluate|report
--output RUN [--arm RL|SFT|Init] [--smoke] [--checkpoint PATH] [--budget-from RUN].
Samples real conditional left/right/unknown token actions, not invented text
completions. Only language LoRA learns; fixed routing uses bound public states.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from . import decoupled_router as parent
from . import conservative_router as router
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT,Replay
from .pipeline_v1 import Policy,FORCED_PREFIX,available_gpu,load_policy
from .pipeline_training import load_trainable,activate,named_hash,saved_hash,advantages
from .visual_sft_eval import checkpoint_identity
from .visual_training import claim_gpu

ART=ROOT/'artifacts/answer_bandit_v1'
SIDES=('left','right','unknown')
SEED=20261113


def loss_rl(current,old,reference,actions,advantage):
    import torch
    ratio=(current[actions]-old[actions]).exp();a=torch.as_tensor(advantage,device=current.device)
    gain=torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
    kl=(reference.exp()*(reference-current)).sum()
    return -gain+.02*kl,kl,ratio


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('frozen')
    p,f=parent.protocol();ART.mkdir(exist_ok=True);items=read_jsonl(parent.ART/'fit.jsonl');folds=read_jsonl(router.ART/'folds.jsonl');raw=router.COLLECT/'raw.jsonl'
    if json.loads((router.COLLECT/'status.json').read_text())['raw_sha256']!=sha256(raw):raise ValueError('teacher changed')
    by={(r['question_id'],r['mode']):r for r in read_jsonl(raw)};labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    if len(items)!=len(folds) or any(r['question_id']!=v['question_id'] or r['source_group']!=v['source_group'] for r,v in zip(items,folds)):raise ValueError('fold alignment')
    train=[r for r,v in zip(items,folds) if v['fold']!=0];held=[r for r,v in zip(items,folds) if v['fold']==0]
    if {r['source_group'] for r in train}&{r['source_group'] for r in held}:raise ValueError('source leak')
    sources=list(dict.fromkeys(r['source_group'] for r in train));order=np.random.default_rng(SEED).permutation(len(sources))[:16];chosen={sources[i] for i in order};visits=[r for i in order for r in train if r['source_group']==sources[i]]
    if len(visits)!=32 or len(held)!=104:raise ValueError('unexpected denominator')
    x=[by[r['question_id'],'D']['feature']['features'] for r in train];y=[int(by[r['question_id'],'T']['semantic_answer']==labels[r['question_id']])-int(by[r['question_id'],'D']['semantic_answer']==labels[r['question_id']]) for r in train]
    head=dict(router.ridge(x,y,list(range(32,39)),.2),threshold=0.,no_call=False);write_json(ART/'router.json',head)
    for name,rows in [('train_pool',train),('train',visits),('held',held)]:write_jsonl(ART/(name+'.jsonl'),rows)
    routes=[]
    for r in visits+held:
        feat=by[r['question_id'],'D']['feature'];routes.append(dict(question_id=r['question_id'],feature=feat,decision=router.predict(head,feat['features']),teacher_raw_sha256=sha256(raw)))
    write_jsonl(ART/'routes.jsonl',routes)
    write_json(ART/'protocol.json',dict(version='answer_bandit_v1',seed=SEED,parent_protocol_sha256=sha256(parent.ART/'protocol.json'),folds_sha256=sha256(router.ART/'folds.jsonl'),teacher_raw_sha256=sha256(raw),
        files={n:sha256(ART/n) for n in ('router.json','train_pool.jsonl','train.jsonl','held.jsonl','routes.jsonl')},sources={'answer_bandit.py':sha256(__file__)},
        split='original source fold0=104 held, remaining408 route fit;16 seeded complete training sources32 questions; held historically exposed and exploratory only',
        route='fixed7-dimensional ridge0.2 fit only408 training rows; actual original Control public features bound by hash, replay routing, no label/ID passed into head',
        action_space=list(SIDES),temperature=.8,answer_interface='one actual no-cache model forward at forced answer prefix; categorical distribution renormalized over three real side tokens; no free text/schema generation',
        rl=dict(updates=8,questions_per_update=4,samples_per_question=4,learning_rate=1e-5,weight_decay=0.,clip_norm=1.,reward='int(sampled side==accepted gold)',advantage='within-question sample std correction1 +1e-4; zero variance stays zero',loss='single on-policy clipped ratio objective eps0.2 plus exact KL(reference||current) beta0.02; no resampling',reference='same frozen Control adapter'),
        sft='same initial adapter, route, question order and three-class CE+same exact KL; cycle32 questions until measured model workflow reaches RL budget at complete4-question step; max64steps, report overrun, not equal FLOPs',
        smoke='first8 training questions;2 realRLupdates, independent fresh Control; require reward variance, nonzero gradient/update, immutable reference and separate-process exact checkpoint reload; formal starts fresh',
        evaluation='104 historically exposed source-held questions; Init/RL/SFT each actual D, replay-routed R and same-route unmarked RO forwards; no new live backend; final checkpoints only',
        gate='RL R correct strictly exceeds own D, own RO, Init R and SFT R, pairs>=all4; engineering real sampling/update/reload required; even pass requires next-stage actual online evaluation before goal complete',
        resume_supported=False,evidence_verified=False))
    return dict(status='frozen',sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f=parent.protocol();c=json.loads((ART/'protocol.json').read_text())
    if sha256(parent.ART/'protocol.json')!=c['parent_protocol_sha256'] or sha256(router.COLLECT/'raw.jsonl')!=c['teacher_raw_sha256'] or sha256(router.ART/'folds.jsonl')!=c['folds_sha256']:raise ValueError('parent inputs changed')
    for n,h in c['files'].items():
        if sha256(ART/n)!=h:raise ValueError('input changed '+n)
    if sha256(__file__)!=c['sources']['answer_bandit.py']:raise ValueError('source changed')
    return p,f,c


def setup(output,action,p):
    from .provenance import snapshot
    gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=dict(action=action,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']))
    write_json(out/'config.json',cfg);return out,cfg


def forward(policy,history):
    """One actual last-position forward; finite categorical action probabilities."""
    import torch
    batch=policy.batch(history,FORCED_PREFIX).to(policy.model.device);ids=[policy.processor.tokenizer.encode(s,add_special_tokens=False) for s in SIDES]
    if any(len(v)!=1 for v in ids):raise ValueError('side tokenization')
    torch.cuda.synchronize();tick=time.perf_counter();logits=policy.model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float();logp=torch.log_softmax(logits[[v[0] for v in ids]]/.8,dim=0);torch.cuda.synchronize()
    record=dict(input_ids=batch['input_ids'][0].tolist(),side_token_ids=[v[0] for v in ids],side_logits=logits[[v[0] for v in ids]].detach().cpu().tolist(),logprobs=logp.detach().cpu().tolist(),side_vocab_mass=float(logits[[v[0] for v in ids]].logsumexp(0).sub(logits.logsumexp(0)).exp().detach()),seconds=time.perf_counter()-tick)
    if not torch.isfinite(logp).all():raise ValueError('nonfinite')
    return logp,record


def context(item,mode,provider,out):
    tool=provider(item['image'],item['question']) if mode!='D' else None
    return parent.make_history(item,mode,tool,out),tool


def train(output,arm,smoke=False,budget_from=None):
    import torch
    p,f,c=protocol();out,cfg=setup(output,'train_'+arm,p);updates=0
    try:
        if arm not in ('RL','SFT') or (smoke and arm!='RL'):raise ValueError('arm')
        q=dict(p,seed=SEED,initial_adapter=f['answer_adapter'],initial_trainable_sha256=f['answer_lora_sha256']);model,processor,named=load_trainable(q,True);policy=Policy(model,processor);initial={n:v.detach().float().cpu().clone() for n,v in named.items()}
        cfg.update(arm=arm,smoke=smoke,initial_lora_sha256=named_hash(named),parameter_order=list(named));write_json(out/'config.json',cfg)
        provider=Replay(p);routes={r['question_id']:r for r in read_jsonl(ART/'routes.jsonl')};items=read_jsonl(ART/'train.jsonl')[:8 if smoke else 32];labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};generator=torch.Generator(device='cpu').manual_seed(SEED)
        optimizer=torch.optim.AdamW(named.values(),lr=1e-5,weight_decay=0.,betas=(.9,.999),eps=1e-8);optimizer.zero_grad(set_to_none=True)
        budget=None
        if arm=='SFT':
            previous=json.loads((Path(budget_from)/'training.json').read_text())
            if not previous['effective_update'] or previous['smoke']:raise ValueError('invalid RL budget')
            budget=previous['model_workflow_seconds']
        maximum=2 if smoke else 8 if arm=='RL' else 64;workflow=0.;variance_groups=0;positive_steps=0;max_drift=0.;sampled=0;prepared=[]
        for r in items:
            if sha256(r['image'])!=r['image_sha256']:raise ValueError('image changed')
            call=routes[r['question_id']]['decision']['call'];h,tool=context(r,'T' if call else 'D',provider,out);prepared.append((r,h,tool))
        with (out/'records.jsonl').open('x') as records,(out/'steps.jsonl').open('x') as steps:
            for step in range(maximum):
                loss_sum=0.;step_variance=0;step_begin=workflow
                for offset in range(4):
                    item,h,tool=prepared[(step*4+offset)%len(prepared)];gold=SIDES.index(labels[item['question_id']]);activate(model,'default');model.eval()
                    old_rec=None;actions=None;rewards=None;adv=None
                    if arm=='RL':
                        with torch.no_grad():old,old_rec=forward(policy,h)
                        workflow+=old_rec['seconds'];actions=torch.multinomial(old.exp().cpu(),4,replacement=True,generator=generator).tolist();rewards=[float(a==gold) for a in actions];adv,std=advantages(rewards);step_variance+=int(std>0);sampled+=4
                    activate(model,'reference');model.eval()
                    with torch.no_grad():reference,ref_rec=forward(policy,h)
                    workflow+=ref_rec['seconds'];activate(model,'default');model.train();current,cur_rec=forward(policy,h);workflow+=cur_rec['seconds']
                    if arm=='RL':
                        drift=float((current.detach()-old).abs().max());max_drift=max(max_drift,drift)
                        if drift>1e-5:raise ValueError('sampling/update probability drift')
                        if step==0 and float((old-reference).abs().max())>1e-6:raise ValueError('initial reference differs')
                        loss,kl,ratio=loss_rl(current,old,reference,actions,adv)
                    else:
                        kl=(reference.exp()*(reference-current)).sum();loss=-current[gold]+.02*kl
                    torch.cuda.synchronize();tick=time.perf_counter();(loss/4).backward();torch.cuda.synchronize();backward=time.perf_counter()-tick;workflow+=backward;loss_sum+=float(loss.detach())/4
                    row=dict(step=step+1,offset=offset,question_id=item['question_id'],history=h,tool=tool,gold=SIDES[gold],old=old_rec,reference=ref_rec,current=cur_rec,actions=actions,rewards=rewards,advantages=adv,loss=float(loss.detach()),kl=float(kl.detach()),backward_seconds=backward,evidence_verified=False)
                    records.write(json.dumps(row,ensure_ascii=False)+'\n');records.flush()
                torch.cuda.synchronize();tick=time.perf_counter();norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True));optimizer.step();optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();optimizer_seconds=time.perf_counter()-tick;workflow+=optimizer_seconds;updates+=1;variance_groups+=step_variance;positive_steps+=int(norm>0)
                entry=dict(step=updates,loss=loss_sum,gradient_norm=norm,variance_groups=step_variance,model_workflow_seconds=workflow,step_workflow_seconds=workflow-step_begin,optimizer_seconds=optimizer_seconds);steps.write(json.dumps(entry)+'\n');steps.flush();write_json(out/'status.json',dict(status='training',**entry))
                if budget is not None and workflow>=budget:break
        activate(model,'default');final=named_hash(named);delta=sum(float((v.detach().float().cpu()-initial[n]).abs().sum()) for n,v in named.items());ref={n.replace('.reference.','.default.'):v for n,v in model.named_parameters() if '.reference.' in n};refhash=named_hash(ref)
        if refhash!=f['answer_lora_sha256']:raise ValueError('reference mutated')
        model.save_pretrained(out/'adapter',selected_adapters=['default']);processor.save_pretrained(out/'adapter');serialized=saved_hash(out/'adapter/adapter_model.safetensors',list(named))
        if serialized!=final:raise ValueError('serialization mismatch')
        # Reload probe payload is evaluated after save, then independently reloaded in another process.
        model.eval();probe=[]
        for item,h,tool in prepared[:4]:
            with torch.no_grad():_,rec=forward(policy,h)
            probe.append(dict(question_id=item['question_id'],history=h,record=rec))
        write_jsonl(out/'reload_probe.jsonl',probe)
        result=dict(status='complete',arm=arm,smoke=smoke,updates=updates,positive_gradient_steps=positive_steps,variance_groups=variance_groups,sampled_actions=sampled,initial_lora_sha256=f['answer_lora_sha256'],final_lora_sha256=final,reference_sha256=refhash,parameter_l1_change=delta,saved_hash=serialized,adapter=checkpoint_identity(out/'adapter'),model_workflow_seconds=workflow,budget_seconds=budget,budget_reached=budget is None or workflow>=budget,budget_overrun_seconds=None if budget is None else workflow-budget,max_sampling_train_logprob_drift=max_drift,effective_update=delta>0 and positive_steps>0 and (arm!='RL' or variance_groups>0),records_sha256=sha256(out/'records.jsonl'),steps_sha256=sha256(out/'steps.jsonl'),probe_sha256=sha256(out/'reload_probe.jsonl'),evidence_verified=False)
        write_json(out/'training.json',result);write_json(out/'status.json',result)
        if not result['effective_update'] or not result['budget_reached']:raise RuntimeError('ineffective update or budget cap')
        return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',updates=updates,error=repr(exc)));raise


def reload(output,checkpoint):
    import torch
    p,f,c=protocol();out,cfg=setup(output,'reload',p);source=Path(checkpoint).parent;training=json.loads((source/'training.json').read_text());policy=load_policy(p,checkpoint);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
    if actual!=training['final_lora_sha256']:raise ValueError('reload weights')
    model=policy.model;model.eval();records=[];maximum=0.
    for row in read_jsonl(source/'reload_probe.jsonl'):
        with torch.no_grad():_,rec=forward(policy,row['history'])
        if rec['input_ids']!=row['record']['input_ids']:raise ValueError('reload input')
        error=max(abs(a-b) for a,b in zip(rec['logprobs'],row['record']['logprobs']));maximum=max(maximum,error);records.append(dict(question_id=row['question_id'],record=rec,error=error))
    if maximum>1e-5:raise ValueError('reload prediction differs')
    write_jsonl(out/'records.jsonl',records);result=dict(status='complete',loaded_lora_sha256=actual,max_logprob_error=maximum,records_sha256=sha256(out/'records.jsonl'));write_json(out/'status.json',result);return result


def evaluate(output,arm,checkpoint=None):
    import torch
    p,f,c=protocol();out,cfg=setup(output,'evaluate_'+arm,p);checkpoint=checkpoint or f['answer_adapter']['path'];policy=load_policy(p,checkpoint);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n});expected=f['answer_lora_sha256'] if arm=='Init' else json.loads((Path(checkpoint).parent/'training.json').read_text())['final_lora_sha256']
    if actual!=expected:raise ValueError('evaluation weights')
    cfg.update(arm=arm,loaded_lora_sha256=actual,checkpoint=checkpoint_identity(checkpoint));write_json(out/'config.json',cfg);provider=Replay(p);routes={r['question_id']:r for r in read_jsonl(ART/'routes.jsonl')};count=0
    with (out/'raw.jsonl').open('x') as stream:
        for item in read_jsonl(ART/'held.jsonl'):
            if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed')
            route=routes[item['question_id']]['decision']
            for mode in ('D','R','RO'):
                selected='D' if mode=='D' or not route['call'] else 'T' if mode=='R' else 'O';h,tool=context(item,selected,provider,out)
                with torch.no_grad():_,record=forward(policy,h)
                row=dict(question_id=item['question_id'],source_group=item['source_group'],arm=arm,mode=mode,selected=selected,route=route,history=h,tool=tool,record=record,semantic_answer=SIDES[int(np.argmax(record['logprobs']))],output_kind='categorical_side_action',evidence_verified=False)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1;write_json(out/'status.json',dict(status='running',completed=count,total=312))
    if named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})!=actual:raise ValueError('evaluation mutated')
    result=dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),loaded_lora_sha256=actual);write_json(out/'status.json',result);return result


def report(output):
    p,f,c=protocol();run=Path(output);labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])};items=read_jsonl(ART/'held.jsonl');results={}
    for arm in ('Init','RL','SFT'):
        out=run/('eval_'+arm);status=json.loads((out/'status.json').read_text());rows=read_jsonl(out/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
        if status['status']!='complete' or sha256(out/'raw.jsonl')!=status['raw_sha256'] or len(rows)!=312 or len(by)!=312:raise ValueError('evaluation denominator')
        for mode in ('D','R','RO'):
            values=[by[r['question_id'],mode]['semantic_answer']==labels[r['question_id']] for r in items];results[arm+'_'+mode]=dict(correct=sum(values),pairs=sum(all(values[i:i+2]) for i in range(0,104,2)),calls=sum(by[r['question_id'],mode]['selected']!='D' for r in items))
    baseline=['RL_D','RL_RO','Init_R','SFT_R'];gate=all(results['RL_R']['correct']>results[k]['correct'] and results['RL_R']['pairs']>=results[k]['pairs'] for k in baseline)
    result=dict(status='complete',held_questions=104,results=results,pilot_gain_gate=gate,actual_online_complete=False,goal_complete=False,evidence_verified=False);write_json(ART/'results.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','train','reload','evaluate','report']);parser.add_argument('--output');parser.add_argument('--arm',choices=['RL','SFT','Init']);parser.add_argument('--smoke',action='store_true');parser.add_argument('--checkpoint');parser.add_argument('--budget-from');a=parser.parse_args()
    result=prepare() if a.action=='prepare' else train(a.output,a.arm,a.smoke,a.budget_from) if a.action=='train' else reload(a.output,a.checkpoint) if a.action=='reload' else evaluate(a.output,a.arm,a.checkpoint) if a.action=='evaluate' else report(a.output)
    print(json.dumps(result,ensure_ascii=False))
