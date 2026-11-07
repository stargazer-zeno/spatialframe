"""Versioned resources and selection for bounded categorical answer RL v2.

Usage: python -m mirrorframe.answer_bandit_v2 prepare|train|evaluate|online
--output RUN. Frozen Init/router and train408/dev104/endpoint72 metadata feed
independent workers; endpoint observations are opened only after model freeze.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import subprocess
import os
from . import answer_bandit as prior
from . import conservative_router as router
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT
from .visual_sft_eval import checkpoint_identity

ART=ROOT/'artifacts/answer_bandit_v2'
ENV='/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python'
SEEDS=(20261120,20261121,20261122)
GRID=[dict(candidate=f'b{beta:g}_lr{lr:g}',lr=lr,beta=beta) for beta in (.02,.005) for lr in (3e-6,1e-5,3e-5)]


def validate_splits(train,dev,endpoint):
    sets=[train,dev,endpoint]
    for rows,n in zip(sets,(408,104,72)):
        groups=defaultdict(list)
        if len(rows)!=n or len({r['question_id'] for r in rows})!=n:raise ValueError('split denominator')
        for row in rows:groups[row['source_group']].append(row)
        if len(groups)!=n//2 or any(len(v)!=2 or {x['frame'] for x in v}!={'body','screen'} for v in groups.values()):raise ValueError('source pair')
    for key in ('source_group','image_sha256','pair_id','question_id'):
        for i in range(3):
            for j in range(i):
                if {r[key] for r in sets[i]}&{r[key] for r in sets[j]}:raise ValueError('split overlap '+key)


def order_ids(rows,seed,epoch):
    ids=sorted(r['question_id'] for r in rows)
    random.Random(seed+epoch*1000003).shuffle(ids)
    return ids


def learning_rate(step,peak):
    # Repeats truncate the same 306-step schedule; no re-scaled early schedule.
    return peak*(step/8 if step<=8 else max(0.,(306-step)/(306-8)))


def choose(rows):
    if not rows:raise ValueError('no complete paired candidates')
    return max(rows,key=lambda r:(r['pairs'],r['correct'],-r['epoch'],-r['lr'],r['beta']))


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('already frozen')
    p,f,old=prior.protocol();ART.mkdir(exist_ok=True)
    train=read_jsonl(prior.ART/'train_pool.jsonl');dev=read_jsonl(prior.ART/'held.jsonl')
    endpoint=read_jsonl(ROOT/'artifacts/utility_policy_v1/held.jsonl');validate_splits(train,dev,endpoint)
    if checkpoint_identity(f['answer_adapter']['path'])!=f['answer_adapter']:raise ValueError('Init identity')
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    for item in train+dev+endpoint:
        lab=labels[item['question_id']]
        if not lab['accepted'] or lab['question_version']!=item['question_version'] or sha256(item['image'])!=item['image_sha256']:raise ValueError('data identity')
    for name,rows in [('train',train),('dev',dev),('endpoint',endpoint)]:write_jsonl(ART/(name+'.jsonl'),rows)
    head=json.loads((prior.ART/'router.json').read_text());write_json(ART/'router.json',head)
    raw=read_jsonl(router.COLLECT/'raw.jsonl');by={r['question_id']:r for r in raw if r['mode']=='D'}
    routes=[dict(question_id=r['question_id'],feature=by[r['question_id']]['feature'],decision=router.predict(head,by[r['question_id']]['feature']['features'])) for r in train+dev]
    write_jsonl(ART/'routes.jsonl',routes)
    core=['answer_bandit.py','answer_bandit_online.py','pipeline_training.py','pipeline_v1.py','pipeline_resources.py','decoupled_router.py','conservative_router.py','single_turn_teacher.py','trajectory_dialogue.py','visual_training.py']
    sources={str((ROOT/'src/mirrorframe'/n).relative_to(ROOT)):sha256(ROOT/'src/mirrorframe'/n) for n in core}
    for file in list((ROOT/'src/mirrorframe').glob('answer_bandit_v2*.py'))+list((ROOT/'scripts').glob('*answer_bandit_v2*.py')):sources[str(file.relative_to(ROOT))]=sha256(file)
    c=dict(version='answer_bandit_v2',parent_protocol_sha256=sha256(prior.ART/'protocol.json'),initial_adapter=f['answer_adapter'],initial_lora_sha256=f['answer_lora_sha256'],
        files={n:sha256(ART/n) for n in ('train.jsonl','dev.jsonl','endpoint.jsonl','router.json','routes.jsonl')},sources=sources,
        labels_sha256=sha256(p['labels']),teacher_raw_sha256=sha256(router.COLLECT/'raw.jsonl'),seed=20261119,repeat_seeds=list(SEEDS),grid=GRID,
        training=dict(epochs=3,questions_per_epoch=408,questions_per_update=4,updates=306,samples_per_question=8,temperature=.8,warmup=8,
            schedule='linear306; repeats truncate at selected epoch retaining same LR at same step',weight_decay=0.,betas=[.9,.999],eps=1e-8,clip_norm=1.,clip_ratio=.2,
            reward='int(side==gold); no action cost or call bonus',reference='frozen Init',loss_rl='mean clipped ratio advantage + beta KL(ref||current)',loss_sft='3-class CE + same beta KL(ref||current)',
            order='sorted question IDs shuffled by random.Random(seed+epoch*1000003); same per paired seed',smoke='2 steps from original frozen v1 smoke8 train questions, fresh Init, 8 samples/question'),
        selection='complete paired six-grid runs only; max pairs, correct, earliest epoch, lower lr, higher beta; never fallback Init',
        budget=dict(total_seconds=86400,screen_seconds=43200,repeat_seconds=28800,support_seconds=14400,accounting='sum worker elapsed wall seconds including load/save/evaluation; active workers charged continuously; no CPU audit charge',reserve_guard_seconds=30),
        endpoint='72 metadata only before 6 repeat adapters frozen; no held inference/route extraction before freeze; one live observed input per selected question shared across seven models',
        exposure='historically exposed development; endpoint right-body-heavy and no lower-left; not independent generalization',
        bootstrap=dict(seed=20261123,repetitions=2000,unit='source_group',seed_aggregation='average seed outcomes within source before bootstrap'),resume_supported=False,evidence_verified=False)
    write_json(ART/'protocol.json',c)
    write_json(ART/'distribution.json',{n:dict(Counter(r['part']+'/'+r['frame']+'/'+labels[r['question_id']]['semantic_answer'] for r in rows)) for n,rows in [('train',train),('dev',dev),('endpoint',endpoint)]})
    return dict(status='frozen',protocol_sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f,_=prior.protocol();c=json.loads((ART/'protocol.json').read_text())
    if sha256(prior.ART/'protocol.json')!=c['parent_protocol_sha256']:raise ValueError('parent changed')
    if sha256(p['labels'])!=c['labels_sha256']:raise ValueError('labels changed')
    for file,digest in c['files'].items():
        if sha256(ART/file)!=digest:raise ValueError('input changed '+file)
    for file,digest in c['sources'].items():
        if sha256(ROOT/file)!=digest:raise ValueError('frozen source changed '+file)
    return p,f,c


def setup(args,action):
    from .visual_training import claim_gpu
    from .provenance import snapshot
    p,f,c=protocol();gpu=claim_gpu(args.gpu);out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=dict(action=action,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,command=list(__import__('sys').argv),
        protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']),resume_supported=False)
    write_json(out/'config.json',cfg);write_json(out/'status.json',dict(status='starting',pid=os.getpid(),host=os.uname().nodename))
    return p,f,c,out,cfg


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','train','evaluate','online'])
    parser.add_argument('--output');parser.add_argument('--gpu');parser.add_argument('--arm',choices=['RL','SFT'],default='RL')
    parser.add_argument('--lr',type=float,default=1e-5);parser.add_argument('--beta',type=float,default=.02);parser.add_argument('--seed',type=int,default=20261119)
    parser.add_argument('--epochs',type=int,default=3);parser.add_argument('--smoke',action='store_true');parser.add_argument('--train-dir');parser.add_argument('--freeze');parser.add_argument('--final-only',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':result=prepare()
    elif args.action=='online':
        from .answer_bandit_v2_online import run
        result=run(args)
    else:
        from .answer_bandit_v2_train import train,evaluate
        result=(train if args.action=='train' else evaluate)(args)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
