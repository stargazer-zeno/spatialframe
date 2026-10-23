"""Persistent-controller entrypoints for v1 smoke, teacher and full evaluation.

Run python -m mirrorframe.visual_agent_run ACTION --output DIR [--gpu UUID].
Inputs are frozen resources; raw outputs and source snapshots are immutable.
No inference resumes partial files and no inference entrypoint reads labels.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from .io import read_jsonl, write_json, sha256
from .visual_agent_data import ART, ROOT, SOURCE, protocol, prepare, Cache, build_training
from .visual_agent_dialogue import evaluate_one
from .visual_sft_eval import checkpoint_identity
from .visual_training import claim_gpu
from .trajectory_policy import DialoguePolicy


class BoundedPolicy(DialoguePolicy):
    def generate(self,history,max_new_tokens):
        from .trajectory_dialogue import materialize
        policy=self.policy;torch=policy.torch
        started=time.perf_counter()
        messages=materialize(history)
        batch=policy.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_dict=True,return_tensors='pt').to(policy.model.device)
        if batch['input_ids'].shape[1]+max_new_tokens>8192:raise ValueError('context limit exceeded')
        tick=time.perf_counter()
        with torch.inference_mode():
            output=policy.model.generate(**batch,max_new_tokens=max_new_tokens,do_sample=False)
        torch.cuda.synchronize()
        new=output[:,batch['input_ids'].shape[1]:]
        return dict(text=policy.processor.batch_decode(new,skip_special_tokens=True)[0],
            input_tokens=int(batch['input_ids'].shape[1]),generated_tokens=int(new.shape[1]),
            elapsed_seconds=time.perf_counter()-started,generation_seconds=time.perf_counter()-tick,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//policy.processor.image_processor.merge_size**2)
                if 'image_grid_thw' in batch else 0)


class Live:
    """Actual on-demand backend: pixel/question arguments, no cache or gold reads."""
    def __init__(self,p,out):self.p=p;self.out=Path(out);self.locator=None;self.calls=0
    def __call__(self,image,question):
        from PIL import Image
        from .visual_assistance import DenseLocator,render
        tick=time.perf_counter();self.calls+=1
        dest=self.out/f'actual_tool_{self.calls:03d}';dest.mkdir()
        mapping=self.p['backend'];load_seconds=0
        actual=None;view={}
        try:
            if self.locator is None:
                self.locator=DenseLocator(mapping['grounding'],mapping['pose']['path'])
                load_seconds=time.perf_counter()-tick
            with Image.open(image) as f:
                im=f.convert('RGB');actual=self.locator(im,question)
                view=render(im,actual,'V3',dest/'V3.png')
            status='ok' if actual['status']=='ok' and not view['fallback'] else 'unavailable'
        except Exception as exc:
            if actual is None:
                actual=dict(status='unavailable',failure_kind='backend_exception',error=repr(exc),calls=[],tool_calls=0,elapsed_seconds=0)
            view=dict(fallback=True,failure_kind='render_failed' if actual['tool_calls'] else 'backend_exception',error=repr(exc))
            status='unavailable'
        write_json(dest/'raw.json',dict(image_sha256=sha256(image),question=question,tool=actual,view=view,evidence_verified=False))
        return dict(status=status,view_path=view.get('image') if status=='ok' else None,
            view_sha256=view.get('image_sha256') if status=='ok' else None,failure_kind=view.get('failure_kind') or actual.get('failure_kind'),
            execution_mode='actual_on_demand',current_backend_calls=actual['tool_calls'],current_backend_seconds=actual['elapsed_seconds'],
            historical_backend_calls=0,historical_backend_seconds=0,cache_hits=0,backend_load_seconds=load_seconds,
            dispatch_seconds=time.perf_counter()-tick,actual_record=str(dest/'raw.json'),actual_sha256=sha256(dest/'raw.json'))


def infer(args):
    p=protocol();all_items=read_jsonl(ART/'inputs.jsonl')
    if args.action=='teacher':
        items=[r for r in all_items if r['split'] in ('old_train','new_train')];modes=('C0','FIXED')
    elif args.action in ('smoke','live'):
        items=[r for r in all_items if r['question_id'] in p['smoke_ids']];modes=('C0','FIXED','DYNAMIC')
    else:
        items=[r for r in all_items if r['split'] in ('calibration','old_dev','new_eval')];modes=('C0','FIXED','DYNAMIC')
    adapter=checkpoint_identity(args.adapter or p['initial_adapter']['path'])
    if not args.adapter and adapter!=p['initial_adapter']:raise ValueError('V640 identity differs')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    config=dict(action=args.action,adapter=adapter,protocol_sha256=sha256(ART/'protocol.json'),
        expected_records=len(items)*len(modes),question_ids=[r['question_id'] for r in items],modes=modes,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        host=os.uname().nodename,pid=os.getpid(),command=list(__import__('sys').argv),resume_supported=False)
    write_json(out/'config.json',config);count=0
    try:
        write_json(out/'gpu.json',claim_gpu(args.gpu))
        from .provenance import snapshot
        from .model import HFPolicy
        import torch
        torch.set_num_threads(4);torch.manual_seed(p['seed'])
        config['provenance']=snapshot(out,p['model'])
        tick=time.perf_counter()
        model=HFPolicy(p['model'],adapter=adapter['path'],max_pixels=262144,max_new_tokens=256)
        policy=BoundedPolicy(model);config['model_load_seconds']=time.perf_counter()-tick
        # Hash actual in-memory LoRA tensors, not only files on disk.
        import hashlib
        h=hashlib.sha256()
        for name,value in model.model.named_parameters():
            if 'lora_' in name:
                h.update(name.encode());h.update(value.detach().float().cpu().numpy().tobytes())
        config['loaded_lora_sha256']=h.hexdigest()
        if adapter==p['initial_adapter'] and h.hexdigest()!=p['initial_trainable_sha256']:raise ValueError('loaded initial weights differ')
        if args.adapter:
            expected=json.loads((Path(args.adapter).parent/'training.json').read_text())['final_trainable_sha256']
            if h.hexdigest()!=expected:raise ValueError('saved adapter reload differs')
        write_json(out/'config.json',config)
        provider=Live(p,out) if args.action in ('smoke','live') else Cache(p)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                for mode in modes:
                    torch.cuda.reset_peak_memory_stats()
                    record=evaluate_one(policy,item['image'],item['question'],mode,provider)
                    record.update(question_id=item['question_id'],question_version=item['question_version'],image_sha256=item['image_sha256'])
                    if record['cost']['generated_tokens']>256 or record['cost']['image_encodings']>3:raise ValueError('budget violation')
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=config['expected_records'],pid=os.getpid()))
                    print(args.action,count,config['expected_records'],mode,item['question_id'],flush=True)
        if args.action=='smoke':
            rr=read_jsonl(out/'raw.jsonl')
            if not {'ok','unavailable'}<={r['tool']['status'] for r in rr if r['tool']}:raise ValueError('real smoke lacks success/failure')
        write_json(out/'status.json',dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl')))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc),partial_raw_preserved=True));raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','smoke','teacher','dataset','train','evaluate','live','report'])
    parser.add_argument('--output',required=True);parser.add_argument('--gpu');parser.add_argument('--adapter')
    parser.add_argument('--dataset-dir');parser.add_argument('--teacher');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='dataset':build_training(args.teacher,args.output)
    elif args.action=='train':
        from .visual_agent_training import train
        args.output_dir=args.output
        train(args)
    elif args.action=='report':
        from .visual_agent_report import report
        report(args.output)
    else:infer(args)


if __name__=='__main__':main()
