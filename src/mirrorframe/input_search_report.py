"""Audit raw finite-search outputs and report selection versus frozen dev results.

Usage: python -m mirrorframe.input_search_report calibration|dev.
Reads immutable predictions, protocol and source snapshots. Original raw outputs
are copied unchanged; schema-specific semantic projection is used only in memory
for existing metrics. Neither gold nor auxiliary state repairs a model answer.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from .input_search import ROOT,verify,gold_rows,tool_records,selection_metrics,choose
from .input_variants import GROUPS,request,parse
from .io import read_jsonl,write_json,sha256
from .paired_report import score,transitions
from .overlay_report import pair_transition
from .geometry import iou


def project(records):
    result=[]
    for row in records:
        answer,reason=parse(row['raw']['text'],row['group'])
        if (answer,reason)!=(row['semantic_answer'],row['reason']):raise ValueError('schema parse differs from recorded result')
        # Ephemeral score adapter: on-disk raw is never overwritten or repaired.
        raw=dict(row['raw'],text=json.dumps({'semantic_answer':answer}) if reason is None else '')
        result.append(dict(row,raw=raw))
    return result


def pipeline_cost(group, records, tools):
    """Charge attempted automatic calls even when they return no observation."""
    used = [tools[row['sample_id']] for row in records] if group.endswith('T') else []
    answer_seconds = sum(row['raw']['elapsed_seconds'] for row in records)
    tool_seconds = sum(row['elapsed_seconds'] for row in used)
    return dict(answer_seconds=answer_seconds, tool_seconds=tool_seconds,
        tool_calls=sum(row['tool_calls'] for row in used),
        unavailable_questions=sum(row['status'] != 'ok' for row in used),
        reused_tool_questions=sum(bool(row.get('reused_from')) for row in used),
        tool_plus_answer_seconds=answer_seconds + tool_seconds,
        reviewed_geometry_cost_included=False,
        interpretation='Sum of recorded component timings, including failed tool attempts; '
            'reused historical tools are charged at recorded cost. Not an online end-to-end '
            'latency benchmark; human review/annotation cost excluded for R conditions.')


def geometry_agreement(gold, tools):
    """Describe box agreement without assigning a score to missing observations."""
    result = []
    for row in gold:
        tool = tools[row['sample_id']]
        observation = tool['observations']
        if tool['status'] != 'ok' and observation:
            raise ValueError('unavailable tool contains observations')
        available = tool['status'] == 'ok'
        result.append(dict(sample_id=row['sample_id'], status=tool['status'],
            target_iou=iou(row['target_box'], observation['target_box']) if available else None,
            owner_iou=iou(row['owner_box'], observation['subject_box']) if available else None))
    return result


def load(split):
    protocol=verify();items=json.loads((ROOT/'inputs.json').read_text());tools=tool_records()
    index=json.loads((ROOT/(split+'_execution.json')).read_text());run=Path(index['path'])
    if index['status']!='complete':raise ValueError('inference not complete')
    config=json.loads((run/'config.json').read_text());status=json.loads((run/'status.json').read_text())
    if sha256(run/'config.json')!=index['config_sha256'] or config['protocol_sha256']!=sha256(ROOT/'protocol.json'):
        raise ValueError('config identity mismatch')
    if config['tools_sha256']!=json.loads((ROOT/'tools_execution.json').read_text())['tools_sha256']:raise ValueError('tool identity mismatch')
    for name,digest in protocol['source_sha256'].items():
        if sha256(run/'source_snapshot'/name)!=digest:raise ValueError('inference source differs')
    groups=list(GROUPS) if split=='calibration' else json.loads((ROOT/'selection.json').read_text())['dev_groups']
    if config['groups']!=groups:raise ValueError('candidate list changed')
    if split=='dev' and config['selection']!=json.loads((ROOT/'selection.json').read_text()):raise ValueError('selection changed after dev started')
    gold=gold_rows(split)
    if status!=dict(status='complete',groups=groups,questions=len(gold),records=len(gold)*len(groups)):raise ValueError('incomplete coverage')
    expected={r['sample_id'] for r in gold};predictions={}
    for group in groups:
        rows=read_jsonl(run/(group+'.jsonl'))
        if len(rows)!=len(expected) or {r['sample_id'] for r in rows}!=expected:raise ValueError('duplicate/missing/unexpected predictions')
        for row in rows:
            if row['group']!=group:raise ValueError('group differs')
            item=items[row['sample_id']];payload=request(item,group,tools[row['sample_id']])
            if row['image_path']!=payload['image'] or row['image_sha256']!=sha256(payload['image']):raise ValueError('image differs')
            if row['prompt_sha256']!=hashlib.sha256(payload['prompt'].encode()).hexdigest():raise ValueError('prompt differs')
            if row['raw']['generated_tokens']>protocol['max_new_tokens']:raise ValueError('output budget exceeded')
        project(rows);predictions[group]=rows
    return protocol,run,config,predictions,tools


def analyze(gold,predictions,tools):
    metrics={};details={};classes={}
    wanted={r['sample_id'] for r in gold}
    for group,all_rows in predictions.items():
        rows=[r for r in all_rows if r['sample_id'] in wanted]
        metrics[group],details[group]=score(gold,project(rows))
        metrics[group]['pipeline_cost']=pipeline_cost(group,rows,tools)
        indexed={r['sample_id']:r for r in rows};classes[group]={}
        for frame in ('body','screen'):
            truth=[r for r in gold if r['frame']==frame];matrix=Counter((r['semantic_answer'],parse(indexed[r['sample_id']]['raw']['text'],group)[0]) for r in truth)
            recalls={side:matrix[(side,side)]/sum(r['semantic_answer']==side for r in truth) for side in ('left','right')}
            classes[group][frame]=dict(recall=recalls,balanced_accuracy=sum(recalls.values())/2,
                confusion={side:{str(pred):n for (label,pred),n in matrix.items() if label==side} for side in ('left','right')})
    comparisons={}
    pairs=set(('C0',g) for g in predictions if g!='C0')
    for g in predictions:
        if g.endswith('R') and g[0]+'T' in predictions:pairs.add((g,g[0]+'T'))
    for before,after in sorted(pairs):
        comparisons[before+'__'+after]=dict(**transitions(gold,details[before],details[after]),
            pairs=pair_transition(gold,details[before],details[after]),
            frames={f:transitions([r for r in gold if r['frame']==f],details[before],details[after]) for f in ('body','screen')})
    return dict(groups=metrics,classes=classes,comparisons=comparisons,
        agreement_with_assisted_geometry=geometry_agreement(gold,tools),
        geometry_scope='Per-question descriptive box overlap with assisted human-reviewed '
            'labels, not independent detector accuracy; unavailable observations remain '
            'null, not zero or substituted reviewed geometry. Not a selection criterion.',
        tool_status_counts=dict(Counter(tools[sid]['status'] for sid in wanted)),
        historical_or_actual_tool_seconds=sum(tools[sid]['elapsed_seconds'] for sid in wanted),
        evidence_verified=False,scope='Exploratory same-corpus assisted diagnostic; actual image and output token counts reported; not independent final',
        parsing='Original raw preserved. Each frozen schema is validated before an in-memory semantic projection into shared metrics. State is not used to correct the answer.')


def verify_selection(protocol):
    selected=json.loads((ROOT/'selection.json').read_text());run=Path(selected['calibration_run'])
    metrics={}
    for group in GROUPS:
        file=run/(group+'.jsonl')
        if sha256(file)!=selected['raw_sha256'][group]:raise ValueError('calibration raw changed')
        metrics[group]=selection_metrics(gold_rows('calibration'),read_jsonl(file))
    if metrics!=selected['metrics']:raise ValueError('selection metrics differ')
    spec=protocol['selection']
    for kind,candidates,anchor in [('reviewed',spec['reviewed_candidates'],'CR'),('deployable',spec['deployable_candidates'],'C0'),('no_tool',spec['no_tool_candidates'],'C0')]:
        winner,eligible=choose(metrics,candidates,anchor,spec['body_recall_tolerance'])
        if winner!=selected['winners'][kind] or eligible!=selected['eligible'][kind]:raise ValueError('selection differs from frozen rule')
    expected={'C0','CR','CT',*selected['winners'].values()}
    for group in list(expected):
        if group.endswith('R'):expected.add(group[0]+'T')
        elif group.endswith('T'):expected.add(group[0]+'R')
    if selected['dev_groups']!=[g for g in GROUPS if g in expected]:raise ValueError('dev candidate transfer differs')
    return selected


def build(split):
    protocol,run,config,predictions,tools=load(split)
    out=ROOT/(split+'_results');out.mkdir(exist_ok=False)
    for group in predictions:shutil.copyfile(run/(group+'.jsonl'),out/(group+'.jsonl'))
    if split=='calibration':metrics={'calibration':analyze(gold_rows(split),predictions,tools)};selection=None
    else:
        selection=verify_selection(protocol)
        metrics={part:analyze(gold_rows(part),predictions,tools) for part in ('dev_old','dev_new','dev')}
    write_json(out/'metrics.json',metrics)
    write_json(out/'run_index.json',dict(run=str(run),config=config,selection=selection,
        raw_sha256={group:sha256(out/(group+'.jsonl')) for group in predictions},
        report_source_sha256=sha256(__file__)))
    print(json.dumps({part:{g:round(m['accuracy']*m['n']) for g,m in value['groups'].items()} for part,value in metrics.items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('split',choices=['calibration','dev']);args=parser.parse_args();build(args.split)
