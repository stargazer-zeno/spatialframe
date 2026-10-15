"""Frozen calibration/dev comparison of initial, policy and control adapters.

Usage: python -m mirrorframe.trajectory_evaluation prepare|calibration|select|dev
--variant initial|policy|control. Reuses immutable initial C0/ST answers; other
conditions produce new independent runs. Only reserve train selects fixed mode.
Actual cached tool observations are dispatched lazily and their recorded costs
are charged; replay component sums are not live end-to-end latency measurements.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .io import read_jsonl,write_json,sha256
from .trajectory_tools import ROOT
from .trajectory_policy import GROUPS,DialoguePolicy,evaluate_one
from .trajectory_dialogue import parse_action
from .input_variants import parse,request
from .input_search import gold_rows,tool_records,verify as verify_parent
from .expansion_diagnostic import run_id
from .overlay_diagnostic import free_gpus
from .provenance import snapshot

PARENT=Path('artifacts/input_search_v1')
VARIANTS=('initial','policy','control')


def source_hashes():
    names=('trajectory_evaluation','trajectory_policy','trajectory_dialogue','trajectory_training',
           'input_variants','model','io','provenance')
    return {name:sha256(Path(__file__).with_name(name+'.py')) for name in names}


def parsed_record(row):
    """Reparse raw turns and validate dispatch; never trust cached answers."""
    group=row['group'];turns=row['turns'];expected_tool=group in ('ST','FIXED')
    if group not in GROUPS:raise ValueError('unknown group')
    if group=='DYNAMIC':
        action,reason=parse_action(turns[0]['raw']['text'])
        if action is None:
            answer=None;count=1
        elif action['action']=='answer':
            answer=action['semantic_answer'];reason=None;count=1
        else:
            expected_tool=True;count=2
            if len(turns)!=2:raise ValueError('missing tool answer')
            answer,reason=parse(turns[1]['raw']['text'],'ST')
        if row['action']!=action:raise ValueError('cached action differs')
    else:
        count=1;answer,reason=parse(turns[0]['raw']['text'],'C0' if group=='C0' else 'ST')
    if len(turns)!=count or row['tool_invocations']!=int(expected_tool):
        raise ValueError('dispatch mismatch')
    tokens=sum(t['raw']['generated_tokens'] for t in turns)
    if tokens!=row['generated_tokens'] or tokens>256:
        raise ValueError('output budget/cost mismatch')
    if group=='DYNAMIC' and turns[0]['raw']['generated_tokens']>32:
        raise ValueError('decision budget exceeded')
    if (answer,reason)!=(row['semantic_answer'],row['reason']):raise ValueError('cached parse differs')
    return answer,reason


def metrics(gold,records):
    indexed={r['sample_id']:r for r in records}
    if len(indexed)!=len(records) or set(indexed)!={r['sample_id'] for r in gold}:
        raise ValueError('evaluation coverage mismatch')
    counts=Counter();correct=Counter();pairs=defaultdict(list)
    for row in gold:
        answer,_=parsed_record(indexed[row['sample_id']]);key=row['frame']+'_'+row['semantic_answer']
        counts[key]+=1;value=int(answer==row['semantic_answer']);correct[key]+=value
        pairs[row['pair_id']].append(value)
    if any(len(values)!=2 for values in pairs.values()):raise ValueError('incomplete pairs')
    recalls={key:correct[key]/counts[key] for key in sorted(counts)}
    return dict(total_correct=sum(correct.values()),pair_correct=sum(all(v) for v in pairs.values()),
        recalls=recalls,macro_recall=sum(recalls.values())/len(recalls),
        generated_tokens=sum(row['generated_tokens'] for row in records))


def choose_fixed(values):
    candidates=('ST','FIXED')
    eligible=[g for g in candidates if all(values[g]['recalls']['body_'+s]+1e-12>=
        values['ST']['recalls']['body_'+s]-.05 for s in ('left','right'))]
    def rank(g):
        m=values[g]
        return m['pair_correct'],m['total_correct'],m['macro_recall'],-m['generated_tokens'],-candidates.index(g)
    return max(eligible,key=rank),eligible


def prepare():
    target=ROOT/'evaluation_protocol.json'
    if target.exists():raise FileExistsError(target)
    parent=verify_parent();tool_records()
    original=json.loads((PARENT/'inputs.json').read_text())
    items={sid:{key:item[key] for key in ('sample_id','question','image','image_sha256','split')}
           for sid,item in original.items()}
    write_json(ROOT/'evaluation_inputs.json',items)
    reused={}
    for split,folder in [('calibration','calibration_results'),('dev','dev_results')]:
        for group in ('C0','ST'):
            file=PARENT/folder/(group+'.jsonl');reused[str(file)]=sha256(file)
    write_json(target,dict(name='trajectory_sft_v1_evaluation',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=source_hashes(),
        inputs_sha256=sha256(ROOT/'evaluation_inputs.json'),parent_protocol_sha256=sha256(PARENT/'protocol.json'),
        tools_index_sha256=sha256(PARENT/'tools_execution.json'),initial_reused_sha256=reused,
        model=parent['model'],initial_adapter=str(Path(parent['training_run'])/'adapter'),initial_adapter_sha256=parent['adapter_sha256'],
        seed=20260920,variants=list(VARIANTS),groups=list(GROUPS),max_pixels_per_image=262144,
        max_distinct_images=2,max_image_encodings_per_question=3,max_output_tokens_total=256,max_decision_tokens=32,
        max_locator_invocations=1,max_backend_calls=3,do_sample=False,enable_thinking=False,
        fixed_selection=dict(candidates=['ST','FIXED'],anchor='ST',body_recall_tolerance=.05,
            rank=['pair_correct','total_correct','macro_recall','negative_generated_tokens','earlier_candidate_order']),
        calibration='53reserve train pairs, never optimizer inputs. Choose fixed mode separately per checkpoint; no dynamic threshold/prompt tuning.',
        dev='80old+20new same-corpus pairs; report separately and combined. All4groups reported, no dev selection.',
        budgets='Identical upper bounds, not identical actual cost. FIXED uses original+actual overlay; DYNAMIC adds a learned first turn and re-encodes original. ST remains the previous frozen one-image automatic baseline. C0 is no-tool. Count repeated image encodings, all generated tokens and failed backend calls.',
        tool_mode='Lazy replay of immutable real tool results; charge recorded failed/successful calls and seconds. Answer time plus tool time is a component sum, not measured online latency.',
        scope='Single-seed assisted development study, not independent final; trained control is optimizer-step-matched, not claimed token/GPU-time matched.',
        evidence_verified=False,resume_supported=False))


def verify():
    p=json.loads((ROOT/'evaluation_protocol.json').read_text())
    if source_hashes()!=p['source_sha256']:raise ValueError('frozen evaluation source changed')
    for path,key in ((ROOT/'evaluation_inputs.json','inputs_sha256'),(PARENT/'protocol.json','parent_protocol_sha256'),
                     (PARENT/'tools_execution.json','tools_index_sha256')):
        if sha256(path)!=p[key]:raise ValueError('evaluation inputs changed')
    for path,digest in p['initial_reused_sha256'].items():
        if sha256(path)!=digest:raise ValueError('initial baseline changed')
    items=json.loads((ROOT/'evaluation_inputs.json').read_text())
    for item in items.values():
        if sha256(item['image'])!=item['image_sha256']:raise ValueError('original image changed')
    return p,items,tool_records()


def adapter(variant,p):
    if variant=='initial':
        directory=Path(p['initial_adapter']);identity=p['initial_adapter_sha256']
    else:
        from .trajectory_training import verify as verify_training
        verify_training()
        training=json.loads((ROOT/('training_'+variant+'_execution.json')).read_text())
        if training['status']!='complete' or training['smoke']:raise ValueError('complete full training required')
        directory=Path(training['path'])/'adapter';identity=training['adapter_sha256']
    for name,digest in identity.items():
        if sha256(directory.parent/name)!=digest:raise ValueError('adapter changed')
    return str(directory),identity


def assert_no_other_gpu_job():
    # Same-host project process check; never interferes with other users' jobs.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:argv=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if len(argv)<3 or argv[1]!=b'-m':continue
        for module in (b'mirrorframe.trajectory_teacher',b'mirrorframe.trajectory_training',b'mirrorframe.trajectory_evaluation'):
            if module in argv and any(action in argv for action in (b'C0',b'ST',b'train',b'calibration',b'dev')):
                raise RuntimeError('another project GPU job is still live: '+proc.name)


def infer(variant,split):
    p,items,tools=verify();directory,identity=adapter(variant,p)
    selected=None
    if split=='dev':
        selected=json.loads((ROOT/('selection_'+variant+'.json')).read_text())
        if selected['protocol_sha256']!=sha256(ROOT/'evaluation_protocol.json') or selected['adapter_sha256']!=identity:
            raise ValueError('selection identity mismatch')
    subset=[r for r in items.values() if (r['split']=='calibration')==(split=='calibration')]
    index=ROOT/('evaluation_'+variant+'_'+split+'_execution.json')
    if index.exists():raise FileExistsError('preserve previous evaluation run')
    assert_no_other_gpu_job()
    output=Path('artifacts/runs')/run_id('trajectory_eval_'+variant+'_'+split);output.mkdir(parents=True)
    context=dict(path=str(output),variant=variant,split=split,pid=os.getpid())
    write_json(index,dict(context,status='starting'))
    try:
        began=time.monotonic()
        while True:
            available,raw=free_gpus()
            if available:break
            if time.monotonic()-began>=60:raise RuntimeError('GPU unavailable after60s; waiter exits')
            time.sleep(min(10,max(0,60-(time.monotonic()-began))))
        gpu,uuid=available[0];os.environ['CUDA_VISIBLE_DEVICES']=uuid
        write_json(output/'gpu.json',dict(index=gpu,uuid=uuid,before_load=raw))
        write_json(output/'config.json',dict(context,protocol_sha256=sha256(ROOT/'evaluation_protocol.json'),
            adapter=directory,adapter_sha256=identity,selection=selected,provenance=snapshot(output,p['model'])))
        import torch
        from .model import HFPolicy
        torch.manual_seed(p['seed']);torch.set_num_threads(4)
        policy=DialoguePolicy(HFPolicy(p['model'],max_pixels=p['max_pixels_per_image'],max_new_tokens=256,adapter=directory))
        files={}
        for group in GROUPS:
            reused={};reuse_file=None
            if variant=='initial' and group in ('C0','ST'):
                reuse_file=PARENT/('calibration_results' if split=='calibration' else 'dev_results')/(group+'.jsonl')
                reused={r['sample_id']:r for r in read_jsonl(reuse_file)}
            with (output/(group+'.jsonl')).open('x') as stream:
                for number,item in enumerate(sorted(subset,key=lambda r:r['sample_id']),1):
                    sid=item['sample_id'];tool=tools[sid];torch.cuda.reset_peak_memory_stats()
                    chosen_policy=policy
                    if reused:
                        old=reused[sid];payload=request(item,group,tool)
                        if old['image_sha256']!=sha256(payload['image']) or old['prompt_sha256']!=hashlib.sha256(payload['prompt'].encode()).hexdigest():
                            raise ValueError('baseline input differs')
                        class Replay:
                            def generate(self,history,max_new_tokens):return old['raw']
                        chosen_policy=Replay()
                    result=evaluate_one(chosen_policy,item,group,lambda:tool)
                    if result['tool_calls']>p['max_backend_calls']:raise ValueError('backend budget exceeded')
                    images=[part['image'] for turn in result['turns'] for message in turn['history']
                            if isinstance(message['content'],list) for part in message['content'] if part['type']=='image']
                    if len(images)>p['max_image_encodings_per_question'] or len(set(images))>p['max_distinct_images']:
                        raise ValueError('image budget exceeded')
                    record=dict(sample_id=sid,split=item['split'],group=group,**result,
                        image_sha256={path:sha256(path) for path in set(images)},
                        reused_from=str(reuse_file) if reused else None,
                        reused_sha256=p['initial_reused_sha256'][str(reuse_file)] if reused else None)
                    parsed_record(record)
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                    write_json(output/'status.json',dict(status='running',group=group,records=number))
                files[group]=sha256(output/(group+'.jsonl'))
            print('COMPLETE',variant,split,group,len(subset),flush=True)
        result=dict(context,status='complete',questions=len(subset),records=len(subset)*len(GROUPS),raw_sha256=files)
        write_json(output/'status.json',result);write_json(index,result)
    except Exception as exc:
        result=dict(context,status='failed',error=repr(exc))
        write_json(output/'status.json',result);write_json(index,result)
        raise


def select(variant):
    p,_,_=verify()
    target=ROOT/('selection_'+variant+'.json')
    if target.exists():raise FileExistsError('selection frozen already')
    index=json.loads((ROOT/('evaluation_'+variant+'_calibration_execution.json')).read_text())
    if index['status']!='complete':raise ValueError('complete calibration required')
    run=Path(index['path']);config=json.loads((run/'config.json').read_text())
    if config['protocol_sha256']!=sha256(ROOT/'evaluation_protocol.json'):raise ValueError('calibration protocol differs')
    values={}
    for group in GROUPS:
        file=run/(group+'.jsonl')
        if sha256(file)!=index['raw_sha256'][group]:raise ValueError('calibration raw changed')
        rows=read_jsonl(file)
        if any(row['group']!=group for row in rows):raise ValueError('mixed calibration groups')
        values[group]=metrics(gold_rows('calibration'),rows)
    winner,eligible=choose_fixed(values)
    write_json(target,dict(protocol_sha256=sha256(ROOT/'evaluation_protocol.json'),variant=variant,
        frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),calibration_run=str(run),
        adapter_sha256=config['adapter_sha256'],raw_sha256=index['raw_sha256'],metrics=values,
        fixed_winner=winner,eligible=eligible,dev_groups=list(GROUPS),evidence_verified=False))
    print(variant,winner)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','calibration','select','dev'])
    parser.add_argument('--variant',choices=VARIANTS,default='initial')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='select':select(args.variant)
    else:infer(args.variant,args.action)
