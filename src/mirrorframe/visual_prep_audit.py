"""Independently reparse smoke raw and verify real representation artifacts.

Usage: python -m mirrorframe.visual_prep_audit. Reads immutable execution records
and pixels; writes a derived audit and corrected parsing view, without modifying
raw/model inputs or predicting answers. Checks are engineering evidence only.
"""
from collections import Counter
import json
from pathlib import Path
from PIL import Image
from .io import read_jsonl,write_jsonl,write_json,sha256
from .input_variants import parse
from .visual_assistance import coordinate_text

ROOT=Path('artifacts/visual_assistance_prep_v1')


def audit():
    t=json.loads((ROOT/'smoke_tools_execution.json').read_text());m=json.loads((ROOT/'smoke_model_execution.json').read_text())
    tp=Path(t['path'])/'records.jsonl';mp=Path(m['path'])/'answers.jsonl'
    if t['status']!='complete' or m['status']!='complete':raise ValueError('incomplete execution')
    if sha256(tp)!=t['records_sha256'] or sha256(mp)!=m['answers_sha256']:raise ValueError('modified raw')
    tools=read_jsonl(tp);answers=read_jsonl(mp)
    items={r['sample_id']:r for r in json.loads((ROOT/'smoke_inputs.json').read_text())}
    checks=0
    for r in tools:
        v=r['views'];tool=r['tool'];item=items[r['sample_id']]
        for name,meta in v.items():
            if sha256(meta['image'])!=meta['image_sha256']:raise ValueError('modified representation')
            with Image.open(meta['image']) as im,Image.open(item['image']) as original:
                if im.size!=original.size:raise ValueError('changed view dimensions')
                if name in ('C0','T') or meta['fallback']:
                    if im.convert('RGB').tobytes()!=original.convert('RGB').tobytes():raise ValueError('nonoriginal fallback/C0/T')
            checks+=1
        if v['T']['coordinates']!=v['VT']['coordinates']:raise ValueError('text mismatch')
        if v['V2']['point_positions']!=v['VT']['point_positions']:raise ValueError('VT geometry mismatch')
        if v['V3']['point_positions']!=v['V4']['point_positions']:raise ValueError('V4 point change')
        if any(p not in v['V3']['point_positions'] for p in v['V2']['point_positions']):raise ValueError('missing sparse point')
        if any(p not in v['V4']['point_positions'] for e in v['V4']['edges'] for p in e):raise ValueError('edge endpoint unavailable')
        if tool['status']=='ok' and v['T']['coordinates']!=coordinate_text(tool['observations']):raise ValueError('different T geometry')
        if tool['tool_calls']!=len(tool['calls']) or any(c['seconds']<0 for c in tool['calls']):raise ValueError('cost invalid')
    reparsed=[]
    for r in answers:
        last=r['turns'][-1]
        answer,error=(parse(last['raw']['text'],'C0') if last['kind']!='decision' else (r['semantic_answer'],r['parse_error']))
        reparsed.append(dict(r,semantic_answer=answer,parse_error=error,original_parse_error=r['parse_error']))
        if sum(turn['raw']['generated_tokens'] for turn in r['turns'])>256:raise ValueError('output budget exceeded')
        for turn in r['turns']:
            paths=[c['image'] for h in turn['history'] for c in (h['content'] if isinstance(h['content'],list) else []) if c['type']=='image']
            if [sha256(p) for p in paths]!=turn['image_sha256']:raise ValueError('model image hash mismatch')
        if r['actual_on_demand_invocations']:
            live=json.loads((Path(m['path'])/(r['sample_id']+'_'+r['mode']+'_actual_tool.json')).read_text())
            if live['dispatch_seconds']<0 or live['tool']['is_gold'] is not False:raise ValueError('invalid live call')
    write_jsonl(ROOT/'smoke_reparsed.jsonl',reparsed)
    write_jsonl(ROOT/'smoke_raw.jsonl',answers)
    write_jsonl(ROOT/'smoke_tools_raw.jsonl',tools)
    result=dict(status='passed',raw_model_sha256=sha256(mp),raw_tools_sha256=sha256(tp),image_checks=checks,answers=len(answers),
        modes=dict(Counter(r['mode'] for r in answers)),format_errors=sum(r['parse_error'] is not None for r in reparsed),
        autonomous_calls=sum(r['actual_on_demand_invocations'] for r in answers if r['mode']=='DYNAMIC'),
        specified_live_calls=sum(r['actual_on_demand_invocations'] for r in answers if r['mode']=='FIXED_LIVE'),
        tool_status=dict(Counter(r['tool']['status'] for r in tools)),failures=dict(Counter(r['tool']['failure_kind'] for r in tools if r['tool']['failure_kind'])),
        dense_available_counts=[sum(p['available'] for p in r['tool']['dense_points']) for r in tools],
        correction='Original smoke used ST state parser against answer-only prompt; derived strict C0 reparse, immutable raw retained, no rerun.',
        scope='Engineering smoke, not an independent accuracy evaluation',evidence_verified=False)
    write_json(ROOT/'smoke_audit.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':audit()
