"""Independently check formal question mappings, automatic observations and costs.

Usage: python -m mirrorframe.visual_question_audit smoke|all.
Reads raw caches and actual PNGs, recomputes identities and pixel relationships,
and writes engineering checks without accepting labels or scoring answers.
"""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
from PIL import Image
from .io import read_jsonl, write_json, sha256
from .visual_questions import ROOT, ART, load, execution_key
from .query_repair_v3 import adapt
from .visual_assistance import VARIANTS, coordinate_text, geometry
from .visual_prep_smoke import answer_prompt


def audit(scope):
    protocol,rows=load()
    if scope=='smoke':rows=[r for r in rows if r['pair_id'] in protocol['smoke_pair_ids']]
    records=read_jsonl(ART/(scope+'_question_views.jsonl'))
    mapped={r['question_id']:r for r in records}
    assert len(mapped)==len(records)==len(rows)
    unique={};metrics=defaultdict(Counter);images=0;different=Counter()
    for q in rows:
        r=mapped[q['question_id']];key=execution_key(q,protocol['backend'])
        assert r['question']==q['question'] and r['question_version']==q['question_version']
        assert r['execution_key']==key and sha256(r['execution_file'])==r['execution_sha256']
        if key not in unique:
            c=json.loads(Path(r['execution_file']).read_text());tool=c['tool']
            assert c['key']==key and c['backend']==protocol['backend']
            assert c['image_sha256']==q['image_sha256']==sha256(q['image'])
            assert tool['query_trace']==adapt(q['question'])
            assert tool['is_gold'] is False and tool['evidence_verified'] is False
            assert not {'semantic_answer','body_identity','reviewed_geometry','sample_id','image'}.intersection(tool)
            assert tool['tool_calls']==len(tool['calls'])
            assert all(call['seconds']>=0 for call in tool['calls'])
            with Image.open(q['image']) as im: original=im.convert('RGB');pixels=original.tobytes();size=original.size
            for v,meta in c['views'].items():
                assert sha256(meta['image'])==meta['image_sha256']
                with Image.open(meta['image']) as im:
                    assert im.size==size
                    raw=im.convert('RGB').tobytes()
                    if v in ('C0','T') or meta['fallback']:assert raw==pixels
                    elif raw!=pixels:different[v]+=1
                images+=1
            vv=c['views']
            assert set(vv)==set(VARIANTS)
            assert vv['T']['coordinates']==vv['VT']['coordinates']
            if tool['status']=='ok':
                assert vv['T']['coordinates']==coordinate_text(geometry(tool)) or vv['T']['failure_kind']=='render_failed'
            assert vv['V2']['point_positions']==vv['VT']['point_positions']
            assert vv['V3']['point_positions']==vv['V4']['point_positions']
            assert all(p in vv['V3']['point_positions'] for p in vv['V2']['point_positions'])
            assert all(p in vv['V4']['point_positions'] for edge in vv['V4']['edges'] for p in edge)
            stat=metrics[q['split']]
            stat['unique_executions']+=1
            stat['historical_reused_executions']+=int(c['origin']['historical_cost_not_recharged'])
            if not c['origin']['historical_cost_not_recharged']:
                stat['new_component_calls']+=tool['tool_calls']
                stat['new_tool_seconds']+=tool['elapsed_seconds']
            stat['actual_recorded_component_calls']+=tool['tool_calls']
            stat['render_seconds']+=sum(v['render_seconds'] for v in vv.values())
            unique[key]=c
        c=unique[key];tool=c['tool'];stat=metrics[q['split']]
        stat['questions']+=1;stat['status:'+tool['status']]+=1
        stat['failure:'+str(tool['failure_kind'])]+=1
        stat['points:'+str(sum(p['available'] for p in tool['dense_points']))]+=1
        for warning in tool['query_trace']['warnings']:stat['warning:'+warning]+=1
        for v in VARIANTS:
            assert r['views'][v]['prompt']==answer_prompt(q['question'],c['views'][v]['coordinates'])
            assert {k:val for k,val in r['views'][v].items() if k!='prompt'}==c['views'][v]
    result=dict(status='passed',scope=scope,questions=len(rows),unique_executions=len(unique),
        images_verified=images,non_original_pixel_views=dict(different),
        by_split={k:dict(v) for k,v in metrics.items()},
        formal_inputs_sha256=sha256(ROOT/'inputs.jsonl'),mapping_sha256=sha256(ART/(scope+'_question_views.jsonl')),
        evidence_verified=False,meaning='Engineering consistency, not independent localization accuracy')
    write_json(ART/(scope+'_audit.json'),result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scope',choices=['smoke','all'])
    audit(p.parse_args().scope)
