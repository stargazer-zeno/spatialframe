"""Freeze and execute small old-train actual-tool and model integration checks.

Usage: python -m mirrorframe.visual_prep_smoke prepare|tools|model.
Uses the accepted initial assisted adapter (not selected by dev), 8 stratified
old-train sources plus up to 2 negation cases. No new evaluation predictions.
All model payloads contain pixels/question/public observations only.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time
from PIL import Image
from .io import read_jsonl,write_jsonl,write_json,sha256
from .expansion_diagnostic import run_id
from .visual_assistance import DenseLocator,render,VARIANTS
from .overlay_diagnostic import free_gpus
from .input_variants import parse
from .trajectory_dialogue import first_turn,parse_action
from .trajectory_policy import single_history

ROOT=Path('artifacts/visual_assistance_prep_v1')
DATA=Path('data/annotations/assisted_reviewed_v3/pairs.jsonl')


def prepare():
    path=ROOT/'smoke_protocol.json'
    if path.exists():raise FileExistsError(path)
    rows=[r for r in read_jsonl(DATA) if r['split']=='train'];bodies=[r for r in rows if r['frame']=='body']
    groups=defaultdict(list)
    for r in bodies:
        tags=r.get('human_review',{}).get('confirmed_fields',{}).get('difficulty_tags',[])
        groups[('upper' if 'upper' in r['image'] else 'lower','multi' if 'multi_subject' in tags else 'other')].append(r)
    chosen=[];rng=random.Random(20260920)
    for key in sorted(groups):
        pool=sorted(groups[key],key=lambda r:r['pair_id']);rng.shuffle(pool);chosen+=pool[:2]
    ids={r['pair_id'] for r in chosen}
    for r in sorted(bodies,key=lambda r:r['pair_id']):
        if len(chosen)>=10:break
        if r['pair_id'] not in ids and any(x in r['question'] for x in ('没有','未','不')):chosen.append(r);ids.add(r['pair_id'])
    items=[dict(sample_id=r['sample_id'],pair_id=r['pair_id'],image=str(Path('data/mirrorqa_dedup_v1/images')/r['image']),question=r['question']) for c in chosen for r in rows if r['pair_id']==c['pair_id']]
    for item in items:item['image_sha256']=sha256(item['image'])
    old=json.loads(Path('artifacts/trajectory_sft_v1/evaluation_protocol.json').read_text())
    adapter=Path('/root/nas/spatialframe')/old['initial_adapter']
    for name,digest in old['initial_adapter_sha256'].items():
        if sha256(adapter.parent/name)!=digest:raise ValueError('initial adapter identity mismatch')
    write_json(ROOT/'smoke_inputs.json',items)
    write_json(path,dict(version='visual_assistance_prep_v1',sources=len(chosen),questions=len(items),seed=20260920,
        selection='2 sources per limb x historical multi_subject tag; then at most2 negation sources, without model outputs',
        inputs_sha256=sha256(ROOT/'smoke_inputs.json'),old_data_sha256=sha256(DATA),adapter=str(adapter),
        adapter_sha256=old['initial_adapter_sha256'],parent_protocol_sha256=sha256('artifacts/trajectory_sft_v1/evaluation_protocol.json'),
        model=old['model'],max_pixels=262144,max_new_tokens=256,decision_tokens=32,do_sample=False,
        variants=list(VARIANTS),dynamic_variant='V2',scope='Functional smoke only, old accepted main train. No accuracy improvement claim.',
        failure_policy='Any sparse component missing: original pixels. Dense joints optional, never fabricated.',evidence_verified=False))
    print('Frozen',len(chosen),'sources',len(items),'questions',flush=True)


def inputs():
    p=json.loads((ROOT/'smoke_protocol.json').read_text())
    if sha256(ROOT/'smoke_inputs.json')!=p['inputs_sha256']:raise ValueError('changed smoke inputs')
    items=json.loads((ROOT/'smoke_inputs.json').read_text())
    for item in items:
        if sha256(item['image'])!=item['image_sha256']:raise ValueError('changed pixels')
    return p,items


def tools():
    p,items=inputs();index=ROOT/'smoke_tools_execution.json'
    if index.exists():raise FileExistsError(index)
    mapping=json.loads((ROOT/'resource_map.json').read_text())
    out=Path('artifacts/runs')/run_id('visual_prep_tools');out.mkdir(parents=True)
    identity=dict(path=str(out),host=socket.gethostname(),pid=os.getpid(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write_json(index,dict(identity,status='running'))
    # CPU backend is unchanged, record GPU state even though it allocates none.
    (out/'gpu_before_cpu_load.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    locator=DenseLocator(mapping['grounding'],mapping['pose']['path'])
    results=[]
    for i,item in enumerate(items):
        with Image.open(item['image']) as image:
            im=image.convert('RGB');r=locator(im,item['question'])
            views={v:render(im,r,v,out/f'{i:03d}_{v}.png') for v in VARIANTS}
        results.append(dict(sample_id=item['sample_id'],image_sha256=item['image_sha256'],tool=r,views=views))
        write_jsonl(out/'records.jsonl',results)
        write_json(out/'status.json',dict(identity,status='running',completed=len(results),total=len(items)))
        print('TOOLS',len(results),r['status'],flush=True)
    write_json(index,dict(identity,status='complete',records_sha256=sha256(out/'records.jsonl')))
    write_json(out/'status.json',dict(identity,status='complete',completed=len(results)))


def answer_prompt(question,coordinates=''):
    return ('按当前问题判断身体自身左右或画面左右，不混淆两者。若有标记，橙框为目标，蓝框为人物，绿点为匿名关节点；绿线仅连接真实可用点，不编码身体左右。'
        '自动观察可能错误，应结合原图问题判断。只返回JSON对象，且仅含semantic_answer，值为left、right或unknown。不要解释或代码围栏。\n当前问题：'+question+('\n'+coordinates if coordinates else ''))


def model():
    p,items=inputs();index=ROOT/'smoke_model_execution.json'
    if index.exists():raise FileExistsError(index)
    execution=json.loads((ROOT/'smoke_tools_execution.json').read_text())
    if execution['status']!='complete':raise ValueError('tools not complete')
    tool_path=Path(execution['path'])/'records.jsonl'
    if sha256(tool_path)!=execution['records_sha256']:raise ValueError('changed raw tools')
    records={r['sample_id']:r for r in read_jsonl(tool_path)}
    began=time.monotonic()
    while True:
        available,raw=free_gpus()
        if available:break
        if time.monotonic()-began>=60:
            write_json(index,dict(status='blocked_no_free_gpu',host=socket.gethostname(),pid=os.getpid()));return
        time.sleep(5)
    gpu,uuid=available[0];os.environ['CUDA_VISIBLE_DEVICES']=uuid
    out=Path('artifacts/runs')/run_id('visual_prep_model');out.mkdir(parents=True)
    identity=dict(path=str(out),host=socket.gethostname(),pid=os.getpid(),gpu=dict(index=gpu,uuid=uuid,before_load=raw),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write_json(index,dict(identity,status='running'));write_json(out/'config.json',dict(identity,protocol=p))
    from .model import HFPolicy
    from .trajectory_policy import DialoguePolicy
    import torch
    torch.set_num_threads(4);torch.manual_seed(p['seed'])
    start=time.perf_counter();policy=DialoguePolicy(HFPolicy(p['model'],adapter=p['adapter'],max_pixels=p['max_pixels'],max_new_tokens=256));loaded=time.perf_counter()-start
    with (out/'answers.jsonl').open('x') as stream:
        for item in items:
            record=records[item['sample_id']]
            for mode in list(VARIANTS)+['DYNAMIC','FIXED_LIVE']:
                turns=[];invocations=0
                if mode in ('DYNAMIC','FIXED_LIVE'):
                    history=[first_turn(item['image'],item['question'])]
                    if mode=='DYNAMIC':
                        decision=policy.generate(history,32);action,reason=parse_action(decision['text'])
                        turns.append(dict(kind='decision',history=history,raw=decision))
                    else:
                        decision=dict(generated_tokens=0);action={'action':'locate'};reason=None
                    answer=action.get('semantic_answer') if action else None
                    if action and action['action']=='locate':
                        # Fresh actual runtime call: never mislabel cached observations as on-demand.
                        mapping=json.loads((ROOT/'resource_map.json').read_text());tick=time.perf_counter()
                        (out/(item['sample_id']+'_'+mode+'_gpu_before_cpu_load.txt')).write_text(subprocess.check_output(['nvidia-smi'],text=True))
                        locator=DenseLocator(mapping['grounding'],mapping['pose']['path'])
                        with Image.open(item['image']) as image:
                            im=image.convert('RGB');actual=locator(im,item['question']);view=render(im,actual,'V2',out/(item['sample_id']+'_'+mode+'.png'))
                        write_json(out/(item['sample_id']+'_'+mode+'_actual_tool.json'),dict(tool=actual,view=view,dispatch_seconds=time.perf_counter()-tick))
                        invocations=1
                        payload=dict(image=view['image'],prompt=answer_prompt(item['question'],view['coordinates']))
                        final_history=single_history(payload);result=policy.generate(final_history,256-decision['generated_tokens'])
                        turns.append(dict(kind='tool_answer',history=final_history,raw=result));answer,reason=parse(result['text'],'C0')
                else:
                    view=record['views'][mode]
                    payload=dict(image=view['image'],prompt=answer_prompt(item['question'],view['coordinates']))
                    history=single_history(payload);result=policy.generate(history,256)
                    turns.append(dict(kind='specified_observation_answer',history=history,raw=result));answer,reason=parse(result['text'],'C0')
                row=dict(sample_id=item['sample_id'],mode=mode,turns=turns,semantic_answer=answer,parse_error=reason,
                    actual_on_demand_invocations=invocations,execution_mode='model_autonomous' if mode=='DYNAMIC' else 'specified_action_actual_on_demand' if mode=='FIXED_LIVE' else 'specified_action_cached_real_tool',
                    tool_record_sha256=execution['records_sha256'],model_load_seconds=loaded,evidence_verified=False)
                for turn in turns:
                    turn['image_sha256']=[sha256(c['image']) for h in turn['history'] for c in (h['content'] if isinstance(h['content'],list) else []) if c['type']=='image']
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();print(item['sample_id'],mode,answer,flush=True)
    write_json(index,dict(identity,status='complete',answers_sha256=sha256(out/'answers.jsonl')))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','tools','model']);a=parser.parse_args();globals()[a.action]()
