"""Unified single-V3 Agent CLI and auditable sampling primitives.

Usage: python -m mirrorframe.pipeline_v1 prepare|online|replay|evaluate|live|smoke|
rl|sft|report. Online needs only --image, --question and --checkpoint; frozen
local model/tool mappings supply other defaults. Writes immutable new run dirs.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
from .io import sha256, read_jsonl, write_json
from .pipeline_resources import ROOT, ART, read_protocol, prepare, Replay
from .trajectory_dialogue import materialize, parse_action
from .visual_agent_dialogue import first_turn, tool_history, answer
from .visual_agent_run import Live
from .visual_sft_eval import checkpoint_identity
from .visual_training import claim_gpu

FORCED_PREFIX='{"action":"answer","semantic_answer":"'
MODES=('C0_FORCED_ANSWER','FIXED','DYNAMIC')


def utc_id(label):
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+os.uname().nodename+'_'+label


def available_gpu():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
    for line in rows.splitlines():
        uid,mem,util=line.split(', ')
        if int(mem)<1000 and int(util)<10 and uid not in busy:return uid
    raise RuntimeError('no free GPU; no waiter started')


class Policy:
    """Generate and retain exact per-segment contexts, never re-encode completions."""
    def __init__(self,model,processor,sampling=False):
        self.model=model;self.processor=processor;self.sampling=sampling
    def batch(self,history,prefix=''):
        import torch
        batch=self.processor.apply_chat_template(materialize(history),tokenize=True,
            add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')
        if prefix:
            extra=torch.tensor([self.processor.tokenizer.encode(prefix,add_special_tokens=False)])
            batch['input_ids']=torch.cat([batch['input_ids'],extra],dim=1)
            batch['attention_mask']=torch.ones_like(batch['input_ids'])
            for key in ('token_type_ids','mm_token_type_ids'):
                if key in batch:batch[key]=torch.cat([batch[key],torch.zeros_like(extra)],1)
        return batch
    def generate(self,history,budget,prefix=''):
        import torch
        start=time.perf_counter();batch=self.batch(history,prefix).to(self.model.device)
        n=batch['input_ids'].shape[1]
        if n+budget>8192:raise ValueError('context budget exceeded')
        self.model.eval();self.model.config.use_cache=True
        kwargs=dict(max_new_tokens=budget,do_sample=self.sampling)
        if self.sampling:
            kwargs.update(use_cache=False,temperature=.8,top_p=1.,top_k=0,min_p=None,typical_p=1.,repetition_penalty=1.,
                          no_repeat_ngram_size=0,return_dict_in_generate=True,output_scores=True)
        torch.cuda.synchronize();tick=time.perf_counter()
        vision_calls=[]
        visual=self.model.get_base_model().model.visual
        hook=visual.register_forward_hook(lambda module,args,output: vision_calls.append(1))
        try:
            with torch.no_grad():generated=self.model.generate(**batch,**kwargs)
        finally:hook.remove()
        torch.cuda.synchronize();generation=time.perf_counter()-tick
        output=generated.sequences if self.sampling else generated
        new=output[0,n:];sampled=self.processor.tokenizer.decode(new,skip_special_tokens=True)
        result=dict(text=prefix+sampled,generated_text=sampled,forced_prefix=prefix,
            input_ids=batch['input_ids'][0].tolist(),completion_ids=new.tolist(),
            input_tokens=n,generated_tokens=len(new),elapsed_seconds=time.perf_counter()-start,
            generation_seconds=generation,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//self.processor.image_processor.merge_size**2) if 'image_grid_thw' in batch else 0)
        result['visual_tokens_per_pass']=result['visual_tokens']
        result['vision_forward_calls']=len(vision_calls)
        result['images_per_pass']=int(batch['image_grid_thw'].shape[0]) if 'image_grid_thw' in batch else 0
        result['image_encodings']=result['images_per_pass']*len(vision_calls)
        result['visual_tokens']*=len(vision_calls)
        if self.sampling:
            result['sampling_logprobs']=[float(torch.log_softmax(score[0].float(),-1)[tok]) for score,tok in zip(generated.scores,new)]
        return result
    def scoring_batch(self,turn):
        batch=self.batch(turn['history'],turn['raw']['forced_prefix'])
        if batch['input_ids'][0].tolist()!=turn['raw']['input_ids']:
            raise ValueError('sampling context differs')
        return batch.to(self.model.device)
    def logprobs(self,turn,token_index=None,prepared=None):
        """Use the identical no-cache, one-position BF16 forward as sampling.

        A whole-completion BF16 forward changes numerical policy probabilities.
        Grad callers backpropagate each token immediately; no-grad scorers stack.
        """
        import torch
        raw=turn['raw'];batch=prepared if prepared is not None else self.scoring_batch(turn)
        if token_index is None:
            return torch.cat([self.logprobs(turn,i,batch) for i in range(len(raw['completion_ids']))])
        prefix=torch.tensor([raw['completion_ids'][:token_index]],dtype=torch.long,device=self.model.device)
        inputs=dict(batch)
        inputs['input_ids']=torch.cat([batch['input_ids'],prefix],1)
        inputs['attention_mask']=torch.ones_like(inputs['input_ids'])
        for key in ('token_type_ids','mm_token_type_ids'):
            if key in inputs:inputs[key]=torch.cat([batch[key],torch.zeros_like(prefix)],1)
        logits=self.model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1,:].float()/.8
        token=raw['completion_ids'][token_index]
        return torch.log_softmax(logits,-1)[token].reshape(1)


class OnlineTool(Live):
    """Actual backend only; augment immutable raw with measured component costs."""
    def __call__(self,image,question):
        cold=self.locator is None
        value=super().__call__(image,question)
        raw=json.loads(Path(value['actual_record']).read_text())
        value.update(cold_start=cold,render_seconds=raw['view'].get('render_seconds',0.),
            backend_component_calls=raw['tool'].get('calls',[]))
        return value


def rollout(policy,image,question,mode,provider):
    if mode not in MODES:raise ValueError('unknown control mode')
    tick=time.perf_counter();turns=[];tool=None;action=None;pred=None;reason=None
    if mode!='FIXED':
        history=[first_turn(image,question,direct=mode=='C0_FORCED_ANSWER')]
        raw=policy.generate(history,32 if mode=='DYNAMIC' else 256,
                            FORCED_PREFIX if mode=='C0_FORCED_ANSWER' else '')
        turns.append(dict(kind='decision' if mode=='DYNAMIC' else 'answer',history=history,raw=raw))
        action,reason=parse_action(raw['text'])
        if action and action['action']=='answer':pred=action['semantic_answer']
    if mode=='FIXED' or (mode=='DYNAMIC' and action==dict(action='locate')):
        tool=provider(image,question)
        history=tool_history(image,question,tool)
        raw=policy.generate(history,256-sum(t['raw']['generated_tokens'] for t in turns))
        turns.append(dict(kind='tool_answer',history=history,raw=raw))
        pred,reason=answer(raw['text'])
    cost={k:sum(t['raw'][k] for t in turns) for k in ('input_tokens','generated_tokens','visual_tokens','elapsed_seconds','generation_seconds')}
    cost.update(end_to_end_seconds=time.perf_counter()-tick,
        peak_gpu_bytes=max(t['raw']['peak_gpu_bytes'] for t in turns),
        image_encodings=sum(t['raw'].get('image_encodings',sum(p['type']=='image' for h in t['history'] if isinstance(h['content'],list) for p in h['content'])) for t in turns),
        decision_tokens=turns[0]['raw']['generated_tokens'] if mode=='DYNAMIC' else 0,
        decision_seconds=turns[0]['raw']['elapsed_seconds'] if mode=='DYNAMIC' else 0.,
        final_generation_seconds=turns[-1]['raw']['generation_seconds'] if mode!='DYNAMIC' or tool else 0.)
    cost['action_tokens']=cost['decision_tokens'] if tool else 0
    cost['answer_tokens']=cost['generated_tokens']-cost['action_tokens']
    return dict(mode=mode,control='autonomous' if mode=='DYNAMIC' else 'external_forced',turns=turns,
        action=action,semantic_answer=pred,reason=reason,tool=tool,tool_requests=int(tool is not None),cost=cost,evidence_verified=False)


def load_policy(p,adapter):
    from .model import HFPolicy
    import torch
    torch.set_num_threads(4);torch.manual_seed(p['seed'])
    model=HFPolicy(p['model'],adapter=adapter,max_pixels=262144,max_new_tokens=256)
    return Policy(model.model,model.processor)


def infer(args):
    p=read_protocol();checkpoint=args.checkpoint or p['initial_adapter']['path']
    if args.action in ('online','replay'):
        if not args.image or not args.question:raise ValueError('--image and --question required')
        items=[dict(image=str(Path(args.image).resolve()),question=args.question,image_sha256=sha256(args.image))]
        modes=[args.mode]
    else:
        all_items=read_jsonl(ART/'inputs.jsonl')
        ids=p['live_ids'] if args.action=='live' else p['smoke_ids']
        if args.action in ('live','smoke'):
            byid={r['question_id']:r for r in all_items};items=[byid[k] for k in ids]
        else:items=[r for r in all_items if r['split'] in ('calibration','old_dev','new_eval')]
        modes=args.modes.split(',') if args.modes else (['FIXED','DYNAMIC'] if args.action=='live' else list(MODES))
    out=Path(args.output or ROOT/'artifacts/runs'/utc_id('pipeline_'+args.action)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    config=dict(action=args.action,adapter=checkpoint_identity(checkpoint),protocol_sha256=sha256(ART/'protocol.json'),
        command=list(__import__('sys').argv),host=os.uname().nodename,pid=os.getpid(),modes=modes,
        expected_records=len(items)*len(modes),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        tool_mode='cache_replay' if args.action in ('replay','evaluate') else 'actual_on_demand',resume_supported=False)
    write_json(out/'config.json',config);count=0
    try:
        write_json(out/'gpu.json',claim_gpu(args.gpu or available_gpu()))
        from .provenance import snapshot
        config['provenance']=snapshot(out,p['model'])
        tick=time.perf_counter();policy=load_policy(p,checkpoint)
        config['model_load_seconds']=time.perf_counter()-tick
        config['generation_config']=policy.model.generation_config.to_dict()
        from .pipeline_training import named_hash
        config['loaded_lora_sha256']=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        training_record=Path(checkpoint).parent/'training.json'
        if training_record.exists() and config['loaded_lora_sha256']!=json.loads(training_record.read_text())['final_trainable_sha256']:
            raise ValueError('loaded checkpoint tensors differ from saved training result')
        write_json(out/'config.json',config)
        provider=Replay(p) if config['tool_mode']=='cache_replay' else OnlineTool(p,out)
        with (out/'raw.jsonl').open('x') as stream:
            for i,item in enumerate(items):
                ordered=list(reversed(modes)) if args.action=='live' and i%2 else modes
                for mode in ordered:
                    record=rollout(policy,item['image'],item['question'],mode,provider)
                    if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed during inference')
                    record.update({k:item[k] for k in ('question_id','question_version','image_sha256') if k in item})
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=config['expected_records']))
                    print(args.action,count,config['expected_records'],mode,flush=True)
        write_json(out/'status.json',dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl')))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc),partial_preserved=True));raise
    return str(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','online','replay','evaluate','live','smoke','rl','sft','report','accept'])
    parser.add_argument('--image');parser.add_argument('--question');parser.add_argument('--checkpoint')
    parser.add_argument('--output');parser.add_argument('--gpu');parser.add_argument('--mode',choices=MODES,default='DYNAMIC')
    parser.add_argument('--modes');parser.add_argument('--smoke',action='store_true');parser.add_argument('--budget-from')
    args=parser.parse_args()
    if args.action=='prepare':result=prepare()
    elif args.action in ('rl','sft'):
        from .pipeline_training import train
        result=train(args)
    elif args.action=='accept':
        from .pipeline_accept import acceptance
        result=acceptance(args.output,args.smoke)
    elif args.action=='report':
        from .pipeline_report import report
        result=report(args.output)
    else:result=infer(args)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
