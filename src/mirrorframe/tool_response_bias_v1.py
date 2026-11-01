"""Freeze and execute the five-condition train-only response-bias diagnostic.

Usage: python -m mirrorframe.tool_response_bias_v1 prepare|run --output PATH
[--smoke]. Reads frozen V640 resources and real V3 replay; writes new immutable
selection, control images and exact processor/generation records. Never trains.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import time
from collections import defaultdict
from .io import read_jsonl, write_json, write_jsonl, sha256
from .pipeline_resources import ROOT, ART as INPUTS, Replay
from .agent_teacher_v2 import read_protocol
from .visual_agent_dialogue import first_turn, tool_history, FINAL_INSTRUCTION, answer

ART = ROOT/'artifacts/tool_response_bias_v1'
NEUTRAL = '工具调用已结束，不得再次调用。结合原图与实际返回回答当前问题。只返回一个JSON对象，包含action和semantic_answer两个字段。action必须为answer；semantic_answer只能为left、right或unknown。不得解释或使用代码围栏。'
CONDITIONS = ('D', 'T-old', 'T-neutral', 'O-old', 'O-neutral')


def select(items, labels):
    groups = defaultdict(list)
    for row in items:
        if row['split'] in ('old_train','new_train'):
            groups[row['source_group']].append(row)
    if len(groups) != 640:
        raise ValueError('expected 640 train sources')
    pools = {}
    for key, rows in groups.items():
        if len(rows)!=2 or {r['frame'] for r in rows}!={'body','screen'}:
            raise ValueError('incomplete source')
        body = next(r for r in rows if r['frame']=='body')
        pools.setdefault((body['part'],labels[body['question_id']]['semantic_answer']),[]).append(key)
    rng=random.Random(20260920); chosen=[]; counts={}
    for part in ('upper','lower'):
        for side in ('left','right'):
            pool=sorted(pools.get((part,side),[]))
            counts[part+'/'+side]=len(pool)
            chosen.extend(rng.sample(pool,min(16,len(pool))))
    if len(chosen)<64:
        chosen.extend(rng.sample(sorted(set(groups)-set(chosen)),64-len(chosen)))
    rows=[r for k in chosen for r in sorted(groups[k],key=lambda r:r['frame'])]
    smoke=[r for k in sorted(set(groups)-set(chosen)) for r in sorted(groups[k],key=lambda r:r['frame'])][:4]
    return rows,smoke,counts


def history(item, tool, condition, control=None):
    if condition not in CONDITIONS:
        raise ValueError('condition')
    if condition=='D':
        return [first_turn(item['image'],item['question'],direct=True)]
    h=tool_history(item['image'],item['question'],tool)
    if condition.startswith('O') and tool['status']=='ok':
        if not control: raise ValueError('control image required')
        h[-1]['content'][0]['image']=str(control)
    if condition.endswith('neutral'):
        text=h[-1]['content'][-1]['text']
        assert text.endswith(FINAL_INSTRUCTION)
        h[-1]['content'][-1]['text']=text[:-len(FINAL_INSTRUCTION)]+NEUTRAL
    return h


def prepare():
    from PIL import Image
    if (ART/'protocol.json').exists(): raise FileExistsError('already frozen')
    p=read_protocol()
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    items,smoke,counts=select(read_jsonl(INPUTS/'inputs.jsonl'),labels)
    ART.mkdir(parents=True,exist_ok=True)
    write_jsonl(ART/'selection.jsonl',items)
    write_jsonl(ART/'smoke.jsonl',smoke)
    write_jsonl(ART/'labels.jsonl',[labels[r['question_id']] for r in items+smoke])
    provider=Replay(p); bindings=[]
    for item in items+smoke:
        if sha256(item['image'])!=item['image_sha256']: raise ValueError('original SHA')
        label=labels[item['question_id']]
        if label['question_version']!=item['question_version'] or not label['accepted']: raise ValueError('label identity')
        tool=provider(item['image'],item['question']); control=None
        if tool['status']=='ok':
            if sha256(tool['view_path'])!=tool['view_sha256']:raise ValueError('view SHA')
            with Image.open(tool['view_path']) as view: size=view.size
            control=ART/'controls'/(item['question_id']+'.png');control.parent.mkdir(exist_ok=True)
            with Image.open(item['image']) as image:
                original_size=image.size
                image.convert('RGB').resize(size,Image.Resampling.LANCZOS).save(control)
            control=dict(path=str(control),sha256=sha256(control),size=list(size),original_size=list(original_size),
                         transform='RGB then Pillow LANCZOS resize to exact V3 width,height; PNG',role='artificial_input_ablation_not_tool_output')
        bindings.append(dict(question_id=item['question_id'],tool=tool,control=control))
    write_jsonl(ART/'bindings.jsonl',bindings)
    files=['selection.jsonl','smoke.jsonl','labels.jsonl','bindings.jsonl']
    write_json(ART/'protocol.json',dict(version='tool_response_bias_v1',seed=20260920,conditions=CONDITIONS,
        neutral=NEUTRAL,old=FINAL_INSTRUCTION,stratum_order=['upper/left','upper/right','lower/left','lower/right'],
        selection_method='Python random.Random(20260920), sorted source_group pools, sample min(16,n) per stratum; shortage sample sorted remaining union',
        pools=counts,questions=128,sources=64,smoke_questions=4,files={f:sha256(ART/f) for f in files},
        parent_protocol_sha256=sha256(ROOT/'artifacts/agent_teacher_v2/protocol.json'),adapter=p['initial_adapter'],
        generation=dict(do_sample=False,max_pixels=262144,max_new_tokens=256,max_context_tokens=8192),
        reuse='no historical model answers; unavailable O reuses corresponding T actual generation',
        bootstrap=dict(unit='source_group',replicates=2000,seed=20260920),
        comparisons=[['T-neutral','T-old'],['O-neutral','O-old'],['T-old','O-old'],['T-neutral','O-neutral']],
        limitations=['whole final instruction replacement','first-turn template unchanged','train development stratified sample; no generalization claim','ok is not localization correctness','cache times not online end-to-end'],
        host=os.uname().nodename,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),evidence_verified=False))
    return dict(status='frozen',questions=len(items),pools=counts)


def run(output,smoke=False):
    from .pipeline_v1 import available_gpu,load_policy,FORCED_PREFIX
    from .visual_training import claim_gpu
    from .visual_sft_eval import checkpoint_identity
    from .provenance import snapshot
    p=read_protocol();frozen=json.loads((ART/'protocol.json').read_text())
    for f,s in frozen['files'].items():
        if sha256(ART/f)!=s:raise ValueError('frozen input changed '+f)
    if checkpoint_identity(p['initial_adapter']['path'])!=frozen['adapter']:raise ValueError('adapter changed')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    items=read_jsonl(ART/('smoke.jsonl' if smoke else 'selection.jsonl'))
    bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')}
    config=dict(host=os.uname().nodename,pid=os.getpid(),command=__import__('sys').argv,smoke=smoke,
                protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                adapter=frozen['adapter'],python=__import__('sys').executable,import_root=str(ROOT/'src'),expected_records=len(items)*5)
    write_json(out/'config.json',config);count=0
    try:
        config['gpu']=claim_gpu(available_gpu());config['provenance']=snapshot(out,p['model'])
        tick=time.perf_counter();policy=load_policy(p,p['initial_adapter']['path']);config['model_load_seconds']=time.perf_counter()-tick
        from .pipeline_training import named_hash
        config['loaded_lora_sha256']=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if config['loaded_lora_sha256']!=p['initial_trainable_sha256']:raise ValueError('loaded V640 mismatch')
        config['generation_config']=policy.model.generation_config.to_dict();write_json(out/'config.json',config)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                binding=bindings[item['question_id']];tool=binding['tool'];control=binding['control'];seen={}
                for condition in CONDITIONS:
                    h=history(item,tool,condition,control['path'] if control else None)
                    images=[]
                    for turn in h:
                        if isinstance(turn['content'],list):
                            for part in turn['content']:
                                if part['type']=='image':images.append(dict(path=part['image'],sha256=sha256(part['image'])))
                    reused=None
                    if condition.startswith('O') and tool['status']=='unavailable':
                        reused=condition.replace('O','T',1);raw=copy.deepcopy(seen[reused])
                    else: raw=policy.generate(h,256,FORCED_PREFIX if condition=='D' else '')
                    seen[condition]=raw;pred,error=answer(raw['text'])
                    record=dict(question_id=item['question_id'],condition=condition,history=h,images=images,raw=raw,
                        semantic_answer=pred,reason=error,tool=tool,control=control if condition.startswith('O') else None,
                        reuse_of=reused,question_version=item['question_version'],evidence_verified=False)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=len(items)*5))
                    print(count,condition,item['question_id'],flush=True)
        write_json(out/'status.json',dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc),partial_preserved=True));raise
    return str(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run']);parser.add_argument('--output');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.action=='run' and not args.output:parser.error('--output required')
    print(json.dumps(prepare() if args.action=='prepare' else run(args.output,args.smoke),ensure_ascii=False))

if __name__=='__main__':main()
