"""Audit completed trajectory evaluation and build compact immutable reports.

Usage: python -m mirrorframe.trajectory_report calibration|dev --variant
initial|policy|control. Inputs frozen runs, actual tools and accepted labels;
outputs unchanged raw copies, class/pair/transition/cost metrics and source audit.
Raw answers are never repaired; semantic projection exists only in memory.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import statistics

from .trajectory_evaluation import ROOT,GROUPS,VARIANTS,verify,parsed_record
from .trajectory_dialogue import first_turn,tool_history
from .trajectory_policy import single_history
from .input_variants import request
from .input_search import gold_rows
from .io import read_jsonl,write_json,sha256
from .paired_report import score,transitions
from .overlay_report import pair_transition


def audit_record(row,item,tool):
    """Check exact model history, lazy dispatch and all charged components."""
    answer,reason=parsed_record(row);group=row['group'];turns=row['turns']
    if group=='DYNAMIC':
        expected=[[first_turn(item['image'],item['question'])]]
        if row['tool_invocations']:
            history=tool_history(item['image'],item['question'],tool)
            history[1]['content']=turns[0]['raw']['text'];expected.append(history)
    elif group=='FIXED':expected=[tool_history(item['image'],item['question'],tool)]
    else:expected=[single_history(request(item,group,tool))]
    if [turn['history'] for turn in turns]!=expected:raise ValueError('model history mismatch')
    images=[part['image'] for history in expected for message in history if isinstance(message['content'],list)
            for part in message['content'] if part['type']=='image']
    if len(images)>3 or len(set(images))>2:raise ValueError('view budget mismatch')
    if row['image_sha256']!={path:sha256(path) for path in set(images)}:raise ValueError('view identity mismatch')
    used=bool(row['tool_invocations'])
    if row['tool_status']!=(tool['status'] if used else 'not_called'):raise ValueError('tool status mismatch')
    if row['tool_calls']!=(tool['tool_calls'] if used else 0):raise ValueError('tool call cost mismatch')
    if row['tool_seconds']!=(tool['elapsed_seconds'] if used else 0):raise ValueError('tool timing mismatch')
    for key in ('input_tokens','visual_tokens','generated_tokens'):
        if row[key]!=sum(turn['raw'][key] or 0 for turn in turns):raise ValueError(key+' aggregate mismatch')
    if not math.isclose(row['answer_seconds'],sum(t['raw']['elapsed_seconds'] for t in turns),abs_tol=1e-9):
        raise ValueError('answer timing mismatch')
    return answer,reason


def project(rows):
    """In-memory adapter for shared clustered metrics; disk raw remains intact."""
    values=[]
    for row in rows:
        answer,reason=parsed_record(row)
        raw=dict(text=json.dumps(dict(semantic_answer=answer)) if reason is None else '',
            input_tokens=row['input_tokens'],visual_tokens=row['visual_tokens'],generated_tokens=row['generated_tokens'],
            elapsed_seconds=row['answer_seconds'],generation_seconds=sum(t['raw']['generation_seconds'] for t in row['turns']),
            peak_gpu_bytes=max(t['raw']['peak_gpu_bytes'] for t in row['turns']))
        values.append(dict(sample_id=row['sample_id'],raw=raw))
    return values


def cost(rows):
    components=sorted(row['answer_seconds']+row['tool_seconds'] for row in rows)
    return dict(answer_seconds=sum(r['answer_seconds'] for r in rows),tool_seconds=sum(r['tool_seconds'] for r in rows),
        component_seconds=sum(components),component_median=statistics.median(components),
        component_p95=components[min(len(components)-1,int(.95*len(components)))],
        tool_invocations=sum(r['tool_invocations'] for r in rows),backend_calls=sum(r['tool_calls'] for r in rows),
        failed_tool_questions=sum(r['tool_status']=='unavailable' for r in rows),
        status_counts=dict(Counter(r['tool_status'] for r in rows)),
        model_turns=sum(len(r['turns']) for r in rows),reused_answer_questions=sum(r['reused_from'] is not None for r in rows),
        interpretation='Actual recorded backend costs charged only on dispatch, including failures; historical tool replay. Component sums/quantiles are not observed online latency.')


def analyze(gold,predictions):
    wanted={r['sample_id'] for r in gold};groups={};details={};classes={};actions={}
    for group,all_rows in predictions.items():
        rows=[r for r in all_rows if r['sample_id'] in wanted]
        groups[group],details[group]=score(gold,project(rows));groups[group]['pipeline_cost']=cost(rows)
        indexed={r['sample_id']:r for r in rows};classes[group]={}
        for frame in ('body','screen'):
            truth=[r for r in gold if r['frame']==frame]
            matrix=Counter((r['semantic_answer'],parsed_record(indexed[r['sample_id']])[0]) for r in truth)
            recalls={side:matrix[(side,side)]/sum(r['semantic_answer']==side for r in truth) for side in ('left','right')}
            classes[group][frame]=dict(recall=recalls,balanced_accuracy=sum(recalls.values())/2,
                confusion={side:{str(pred):n for (label,pred),n in matrix.items() if label==side} for side in ('left','right')})
        if group=='DYNAMIC':
            for frame in ('body','screen'):
                for side in ('left','right'):
                    subset=[indexed[r['sample_id']] for r in gold if r['frame']==frame and r['semantic_answer']==side]
                    actions[frame+'_'+side]=dict(n=len(subset),counts=dict(Counter(
                        r['action']['action'] if r['action'] is not None else 'invalid' for r in subset)),
                        tool_unavailable=sum(r['tool_status']=='unavailable' for r in subset))
    comparisons={}
    for before,after in (('C0','ST'),('C0','FIXED'),('C0','DYNAMIC'),('ST','FIXED'),('ST','DYNAMIC'),('FIXED','DYNAMIC')):
        comparisons[before+'__'+after]=dict(**transitions(gold,details[before],details[after]),
            pairs=pair_transition(gold,details[before],details[after]),
            frames={f:transitions([r for r in gold if r['frame']==f],details[before],details[after]) for f in ('body','screen')})
    return dict(groups=groups,classes=classes,actions_by_class=actions,comparisons=comparisons,
        evidence_verified=False,scope='Same-corpus assisted development; clustered bootstrap2000 seed20260920. Predicted state does not repair or verify the answer.')


def build(variant,split):
    p,items,tools=verify()
    index=json.loads((ROOT/('evaluation_'+variant+'_'+split+'_execution.json')).read_text())
    if index['status']!='complete':raise ValueError('complete evaluation required')
    run=Path(index['path']);config=json.loads((run/'config.json').read_text())
    if config['protocol_sha256']!=sha256(ROOT/'evaluation_protocol.json'):raise ValueError('protocol mismatch')
    for name,digest in config['provenance']['source_sha256'].items():
        if sha256(run/'source_snapshot'/name)!=digest:raise ValueError('source snapshot changed')
    for name,digest in p['source_sha256'].items():
        if sha256(run/'source_snapshot'/(name+'.py'))!=digest:raise ValueError('frozen source differs from actual run')
    predictions={};expected={r['sample_id'] for r in gold_rows(split)}
    for group in GROUPS:
        file=run/(group+'.jsonl')
        if sha256(file)!=index['raw_sha256'][group]:raise ValueError('raw changed')
        rows=read_jsonl(file)
        if len(rows)!=len(expected) or {r['sample_id'] for r in rows}!=expected:raise ValueError('raw coverage mismatch')
        for row in rows:
            if row['group']!=group:raise ValueError('mixed group')
            sid=row['sample_id'];audit_record(row,items[sid],tools[sid])
            if row['reused_from'] is not None:
                if variant!='initial' or group not in ('C0','ST'):raise ValueError('unexpected reused answer')
                if sha256(row['reused_from'])!=row['reused_sha256']:raise ValueError('reused answer file changed')
        if variant=='initial' and group in ('C0','ST'):
            originals={r['sample_id']:r for r in read_jsonl(rows[0]['reused_from'])}
            if any(row['turns'][0]['raw']!=originals[row['sample_id']]['raw'] for row in rows):
                raise ValueError('reused raw differs')
        predictions[group]=rows
    result=dict(variant=variant,split=split,run=str(run),protocol_sha256=config['protocol_sha256'],
        adapter_sha256=config['adapter_sha256'],all=analyze(gold_rows(split),predictions))
    if split=='dev':
        for subset in ('dev_old','dev_new'):result[subset]=analyze(gold_rows(subset),predictions)
        selection=json.loads((ROOT/('selection_'+variant+'.json')).read_text())
        if config['selection']!=selection:raise ValueError('dev selection differs')
        result['fixed_selection']=selection
    output=ROOT/('results_'+variant+'_'+split)
    output.mkdir(exist_ok=False)
    for group in GROUPS:shutil.copyfile(run/(group+'.jsonl'),output/(group+'.jsonl'))
    for name in ('config.json','status.json','gpu.json'):shutil.copyfile(run/name,output/name)
    write_json(output/'metrics.json',result)
    write_json(output/'verification.json',dict(status='passed',records=index['records'],raw_sha256=index['raw_sha256'],
        exact_histories_verified=True,image_hashes_verified=True,raw_reparsed=True,dispatch_and_cost_verified=True,
        source_snapshot_verified=True,initial_reused_answers_unchanged=variant=='initial',
        reporter_sha256=sha256(__file__)))
    print(str(output))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('split',choices=['calibration','dev'])
    parser.add_argument('--variant',choices=VARIANTS,required=True);args=parser.parse_args()
    build(args.variant,args.split)
