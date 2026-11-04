"""Frozen relational-tool probe with paired visual and direct-answer controls.

Usage: python -m mirrorframe.relational_tool_probe prepare|run --output RUN
[--smoke]. Preparation freezes train-only cohorts; run uses one GPU sequentially
for base-model grounding and V640 answers, saving exact histories/tokens/views.
No training, online agent claim, inference resume, or automatic retry.
"""
import argparse
import copy
import json
import os
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .agent_teacher_v2 import read_protocol
from .io import read_jsonl, write_json, write_jsonl, sha256
from .pipeline_resources import ROOT, ART as INPUTS, Replay
from .relational_grounding import grounding_history, referent, parse_boxes, render, canvas, GROUND_PROMPT
from .visual_agent_dialogue import first_turn, answer

ART = ROOT/'artifacts/relational_tool_probe_v1'
SEED = 20261105
CONDITIONS = ('OLD_D', 'D', 'O', 'V3', 'BOX', 'CROP')
PROMPT = (
    '根据原图和当前问题判断身体自身左右或画面左右。'
    '若有附加图，它可能是原图副本、自动标框图或人物局部放大图。'
    '蓝框表示自动预测人物，橙框表示自动预测目标，绿点仅为匿名关节点。'
    '自动定位可能错误或不可用，判断目标必须符合问题描述。'
    '只返回一个JSON对象，action只能为answer，semantic_answer只能为left、right或unknown。'
    '不要解释或代码围栏。\n当前问题：'
)


def history(item, condition, view=None, status=None):
    """One user turn in every new arm; only second pixels vary for T/O."""
    if condition not in CONDITIONS:
        raise ValueError('unknown condition')
    if condition == 'OLD_D':
        return [first_turn(item['image'], item['question'], direct=True)]
    content = [dict(type='image', image=item['image'])]
    if condition != 'D':
        if status not in ('ok', 'unavailable'):
            raise ValueError('terminal tool status required')
        if status == 'ok':
            if not view:
                raise ValueError('real image required')
            content.append(dict(type='image', image=str(view)))
        elif view is not None:
            raise ValueError('no invented unavailable view')
    text = PROMPT + item['question']
    if condition != 'D':
        text += '\n附加视图状态：'+status
    content.append(dict(type='text', text=text))
    return [dict(role='user', content=content)]


def sample_sources(items, labels, excluded, count, seed, cohort):
    groups = defaultdict(list)
    for row in items:
        if row['split'] in ('old_train', 'new_train') and row['source_group'] not in excluded:
            groups[row['source_group']].append(row)
    pools = defaultdict(list)
    for key, pair in groups.items():
        if len(pair) != 2 or {r['frame'] for r in pair} != {'body', 'screen'}:
            raise ValueError('invalid source pair')
        body = next(r for r in pair if r['frame'] == 'body')
        if referent(pair[0]['question']) != referent(pair[1]['question']):
            raise ValueError('pair referents differ')
        pools[body['part'], labels[body['question_id']]['semantic_answer']].append(key)
    rng = random.Random(seed)
    selected = []
    for part in ('upper', 'lower'):
        for side in ('left', 'right'):
            keys = rng.sample(sorted(pools[part, side]), count)
            selected.extend(dict(r, cohort=cohort) for key in keys
                            for r in sorted(groups[key], key=lambda x: x['frame']))
    return selected


def prepare():
    if (ART/'protocol.json').exists():
        raise FileExistsError('protocol already frozen')
    p = read_protocol()
    items = read_jsonl(INPUTS/'inputs.jsonl')
    labels = {r['question_id']: r for r in read_jsonl(p['labels'])}
    previous = ROOT/'artifacts/tool_interface_repair_v1'
    old = read_jsonl(previous/'selection.jsonl')
    pilot = sample_sources([r for r in old if r['cohort']=='validation'], labels, set(), 4, SEED, 'pilot')
    excluded = {r['source_group'] for r in old+read_jsonl(previous/'smoke.jsonl')}
    excluded |= {r['source_group'] for r in read_jsonl(ROOT/'artifacts/tool_response_bias_v1/smoke.jsonl')}
    validation = sample_sources(items, labels, excluded, 16, SEED, 'validation')
    excluded |= {r['source_group'] for r in validation}
    # Four sources, one per stratum; smoke is functional, never a prompt-selection set.
    smoke = sample_sources(items, labels, excluded, 1, SEED+1, 'smoke')
    selected = pilot+validation
    for key in ('source_group', 'image_sha256', 'pair_id'):
        sets = [{r[key] for r in cohort} for cohort in (pilot, validation, smoke)]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
            raise ValueError('cohort overlap')
        evaluation = {r[key] for r in items if r['split'] in ('calibration', 'old_dev', 'new_eval')}
        if set.union(*sets) & evaluation:
            raise ValueError('evaluation overlap')
    ART.mkdir(exist_ok=True)
    provider = Replay(p)
    bindings = []
    for row in selected+smoke:
        label = labels[row['question_id']]
        if (not label['accepted'] or label['question_version'] != row['question_version'] or
                sha256(row['image']) != row['image_sha256']):
            raise ValueError('unaccepted/changed input')
        bindings.append(dict(question_id=row['question_id'], old_tool=provider(row['image'],row['question'])))
    write_jsonl(ART/'selection.jsonl', selected)
    write_jsonl(ART/'smoke.jsonl', smoke)
    write_jsonl(ART/'labels.jsonl', [labels[r['question_id']] for r in selected+smoke])
    write_jsonl(ART/'bindings.jsonl', bindings)
    sources = ('relational_grounding.py', 'relational_tool_probe.py')
    write_json(ART/'protocol.json', dict(version='relational_tool_probe_v1', seed=SEED,
        conditions=CONDITIONS, counts=dict(pilot=32,validation=128,smoke=8),
        files={name:sha256(ART/name) for name in ('selection.jsonl','smoke.jsonl','labels.jsonl','bindings.jsonl')},
        sources={name:sha256(ROOT/'src/mirrorframe'/name) for name in sources},
        grounding=dict(model=p['model'],mode='same frozen base with V640 adapter disabled',prompt=GROUND_PROMPT,
                       inputs='original image + verbatim referent, suffix removed',budget=256,greedy=True),
        answering=dict(adapter=p['initial_adapter'],prompt=PROMPT,budget=256,greedy=True,max_pixels=262144),
        base_revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
        hypothesis='Chinese relation-preserving VLM grounding plus single-turn visual consumption; BOX/CROP vs matched O isolate pixels',
        candidate_gate='validation: >=8 available T-correct/D-wrong; >=4 available T-correct/D-wrong/O-wrong, spanning both gold sides; T correct > O correct. No requirement fixed T > D. Exploratory heuristic, not statistical or RL readiness claim.',
        candidate_choice='among BOX/CROP passing, more unique visual corrections then higher pair count then BOX',
        RL_entry='later matched action learning and actual sampling/reward/update checks required; no new RL in this probe',
        bootstrap=dict(unit='source_group',replicates=2000,seed=20260920),
        provenance='historically exposed train pool; pilot already used; new validation excludes two earlier diagnostic cohorts; evidence_verified=false',
        scope='one source grounding per exact image+referent; no manual box substitution, no new labels, no additional prompts after freeze',
        status='frozen', evidence_verified=False))
    return dict(status='frozen',formal=960,smoke=48)


def run(output, smoke=False):
    from .pipeline_v1 import available_gpu, load_policy, FORCED_PREFIX
    from .visual_training import claim_gpu
    from .visual_sft_eval import checkpoint_identity
    from .pipeline_training import named_hash
    from .provenance import snapshot
    p = read_protocol()
    f = json.loads((ART/'protocol.json').read_text())
    for name, digest in f['files'].items():
        if sha256(ART/name) != digest:
            raise ValueError('frozen input changed')
    for name, digest in f['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/name) != digest:
            raise ValueError('frozen source changed')
    if checkpoint_identity(p['initial_adapter']['path']) != f['answering']['adapter']:
        raise ValueError('adapter changed')
    gpu = claim_gpu(available_gpu())  # No waiting and no CPU fallback.
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    items = read_jsonl(ART/('smoke.jsonl' if smoke else 'selection.jsonl'))
    bindings = {r['question_id']:r['old_tool'] for r in read_jsonl(ART/'bindings.jsonl')}
    cfg = dict(host=os.uname().nodename,pid=os.getpid(),command=__import__('sys').argv,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),gpu=gpu,
        protocol_sha256=sha256(ART/'protocol.json'),smoke=smoke,expected_records=len(items)*len(CONDITIONS),
        provenance=snapshot(out,p['model']),resume_supported=False,python=__import__('sys').executable)
    write_json(out/'config.json',cfg)
    count = 0
    try:
        policy = load_policy(p,p['initial_adapter']['path'])
        loaded = named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if loaded != p['initial_trainable_sha256']:
            raise ValueError('loaded V640 differs')
        cfg['loaded_lora_sha256']=loaded
        write_json(out/'config.json',cfg)
        ground = {}
        with (out/'grounding.jsonl').open('x') as stream:
            for item in items:
                key = (item['image_sha256'],referent(item['question']))
                if key in ground:
                    continue
                if sha256(item['image']) != item['image_sha256']:
                    raise ValueError('original image changed')
                h = grounding_history(item['image'],item['question'])
                with policy.model.disable_adapter():
                    if not all(m.disable_adapters for m in policy.model.modules() if hasattr(m,'disable_adapters') and not callable(m.disable_adapters)):
                        raise ValueError('adapter not actually disabled')
                    raw = policy.generate(h,256)
                observation = parse_boxes(raw['text'])
                with Image.open(item['image']) as image:
                    view = render(image,observation,out/'views'/item['source_group'])
                record = dict(image_sha256=item['image_sha256'],referent=key[1],source_group=item['source_group'],
                    history=h,raw=raw,observation=observation,render=view,adapter_disabled=True,evidence_verified=False)
                ground[key]=record
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                write_json(out/'status.json',dict(status='grounding',completed=len(ground),total=len(items)//2))
        if any(m.disable_adapters for m in policy.model.modules() if hasattr(m,'disable_adapters') and not callable(m.disable_adapters)):
            raise ValueError('adapter was not restored')
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                g = ground[item['image_sha256'],referent(item['question'])]
                old = bindings[item['question_id']]
                oldview = None
                if old['status']=='ok':
                    if sha256(old['view_path']) != old['view_sha256']:
                        raise ValueError('old V3 changed')
                    dest=out/'old_views'/(item['question_id']+'.png');dest.parent.mkdir(exist_ok=True)
                    with Image.open(old['view_path']) as im:canvas(im).save(dest)
                    oldview=str(dest)
                seen={}
                for condition in CONDITIONS:
                    status = old['status'] if condition=='V3' else g['render']['status']
                    view = oldview if condition=='V3' else g['render']['views'].get(condition,{}).get('path')
                    h=history(item,condition,view,status)
                    reused = 'O' if condition in ('BOX','CROP') and status=='unavailable' else None
                    raw = copy.deepcopy(seen['O']) if reused else policy.generate(h,256,FORCED_PREFIX)
                    seen[condition]=raw
                    pred,error=answer(raw['text'])
                    images=[dict(path=x['image'],sha256=sha256(x['image'])) for x in h[0]['content'] if x['type']=='image']
                    record=dict(question_id=item['question_id'],cohort=item['cohort'],condition=condition,
                        history=h,raw=raw,images=images,semantic_answer=pred,reason=error,reuse_of=reused,
                        tool_status=status,grounding_source=g['source_group'],evidence_verified=False)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='answering',completed=count,total=cfg['expected_records']))
        write_json(out/'status.json',dict(status='complete',completed=count,grounding_records=len(ground),
            grounding_available=sum(g['observation']['status']=='ok' for g in ground.values()),
            raw_sha256=sha256(out/'raw.jsonl'),grounding_sha256=sha256(out/'grounding.jsonl'),
            finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc),partial_preserved=True))
        raise
    return str(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run']);parser.add_argument('--output');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.action=='run' and not args.output:parser.error('--output required')
    print(json.dumps(prepare() if args.action=='prepare' else run(args.output,args.smoke),ensure_ascii=False))


if __name__=='__main__':main()
