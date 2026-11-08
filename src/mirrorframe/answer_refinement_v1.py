"""One fixed warm-start RL versus extra-SFT experiment after the v2 negative result.

Usage: python -m mirrorframe.answer_refinement_v1 prepare|train|evaluate|online.
Uses accepted SFT adapters, unchanged train408/dev104 and exposed endpoint72.
No search: one epoch per arm/seed; all GPU cost continues the original 24h cap.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from . import answer_bandit_v2 as old
from .io import read_jsonl,write_json,sha256
from .pipeline_resources import ROOT
from .visual_sft_eval import checkpoint_identity
from .answer_bandit_v2 import order_ids

ART=ROOT/'artifacts/answer_refinement_v1'
SEEDS=(20261124,20261125,20261126)


def learning_rate(step,peak):
    return peak*(step/8 if step<=8 else max(0.,(102-step)/94))


def prepare():
    p,f,_=old.protocol();parent_art=ROOT/'artifacts/answer_bandit_v2_recovery'
    if (ART/'protocol.json').exists():raise FileExistsError('already frozen')
    result=json.loads((parent_art/'results/results.json').read_text());audit=json.loads((parent_art/'delivery_audit.json').read_text())
    if result['observed_gain'] or audit['status']!='passed' or not audit['endpoint_complete']:raise ValueError('audited negative parent required')
    parent=Path(json.loads((parent_art/'launch.json').read_text())['run']);state=json.loads((parent/'controller.json').read_text())
    if state['active'] or state['status']!='compute_complete':raise ValueError('parent still active')
    frozen=json.loads((parent_art/'endpoint_freeze.json').read_text());starts={}
    for seed,oldseed in zip(SEEDS,old.SEEDS):
        entry=frozen['models'][f'SFT_{oldseed}']
        if checkpoint_identity(entry['adapter']['path'])!=entry['adapter']:raise ValueError('warm checkpoint changed')
        starts[str(seed)]=dict(adapter=entry['adapter'],lora_sha256=entry['lora_sha256'],parent_seed=oldseed)
    ART.mkdir(exist_ok=True)
    for name in ('train.jsonl','dev.jsonl','endpoint.jsonl','routes.jsonl','router.json','distribution.json'):shutil.copyfile(old.ART/name,ART/name)
    sources=list((ROOT/'src/mirrorframe').glob('answer_refinement_v1*.py'))+list((ROOT/'scripts').glob('*answer_refinement_v1*.py'))
    config=dict(version='answer_refinement_v1',parent_protocol_sha256=sha256(old.ART/'protocol.json'),parent_run=str(parent),parent_controller_sha256=sha256(parent/'controller.json'),
        parent_result_sha256=sha256(parent_art/'results/results.json'),parent_audit_sha256=sha256(parent_art/'delivery_audit.json'),parent_gpu_seconds=state['gpu_wall_seconds'],total_gpu_seconds=86400,
        initial_adapter=f['answer_adapter'],initial_lora_sha256=f['answer_lora_sha256'],warm_starts=starts,seeds=list(SEEDS),
        files={n:sha256(ART/n) for n in ('train.jsonl','dev.jsonl','endpoint.jsonl','routes.jsonl','router.json','distribution.json')},sources={str(x.relative_to(ROOT)):sha256(x) for x in sources},
        training=dict(epochs=1,updates=102,questions=408,questions_per_step=4,samples_per_question=8,lr=1e-5,beta=.02,warmup=8,schedule='linear to zero at step102;101 nonzero steps',
            objective='unchanged sampled clipped categorical correctness RL or three-class CE; KL(ref_warm||current)',reference='paired warm SFT adapter frozen',optimizer='same AdamW, clip norm, assistant conditional probability, renderer and input as v2'),
        selection='none; final epoch only, dev is report-only',exposure='endpoint72 already seen; adaptive exploratory development, not a new held-out test',
        success='mean RL pair gain >0 vs W and matched extra-SFT and Init; mean questions no decline; >=2 seeds positive pairs vs all three for repeatable development gain',
        stop='one fixed comparison; no candidates or seeds added based on results',evidence_verified=False)
    write_json(ART/'protocol.json',config);return dict(status='frozen',sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f,_=old.protocol();c=json.loads((ART/'protocol.json').read_text())
    if sha256(old.ART/'protocol.json')!=c['parent_protocol_sha256'] or sha256(Path(c['parent_run'])/'controller.json')!=c['parent_controller_sha256']:raise ValueError('parent changed')
    for name,digest in c['files'].items():
        if sha256(ART/name)!=digest:raise ValueError('data changed '+name)
    for name,digest in c['sources'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('source changed '+name)
    return p,f,c


def setup(args,action):
    from .visual_training import claim_gpu
    from .provenance import snapshot
    p,f,c=protocol();gpu=claim_gpu(args.gpu);out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    if action!='endpoint':
        start=c['warm_starts'][str(args.seed)];c=dict(c,initial_adapter=start['adapter'],initial_lora_sha256=start['lora_sha256'])
    cfg=dict(action=action,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,command=list(__import__('sys').argv),protocol_sha256=sha256(ART/'protocol.json'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']),resume_supported=False)
    write_json(out/'config.json',cfg);write_json(out/'status.json',dict(status='starting',pid=os.getpid(),host=os.uname().nodename));return p,f,c,out,cfg


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','train','evaluate','online','report']);ap.add_argument('--output');ap.add_argument('--gpu');ap.add_argument('--arm',choices=['RL','SFT'],default='RL');ap.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0]);ap.add_argument('--lr',type=float,choices=[1e-5],default=1e-5);ap.add_argument('--beta',type=float,choices=[.02],default=.02);ap.add_argument('--epochs',type=int,choices=[1],default=1);ap.add_argument('--smoke',action='store_true');ap.add_argument('--train-dir');ap.add_argument('--final-only',action='store_true');ap.add_argument('--freeze');args=ap.parse_args()
    if args.action=='prepare':result=prepare()
    elif args.action=='online':
        from .answer_refinement_v1_online import run
        result=run(args)
    elif args.action=='report':
        from .answer_refinement_v1_report import report
        result=report(args.output)
    else:
        from .answer_refinement_v1_train import train,evaluate
        result=(train if args.action=='train' else evaluate)(args)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
