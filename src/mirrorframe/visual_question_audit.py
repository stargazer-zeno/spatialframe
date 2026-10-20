"""Independently check formal question mappings, automatic observations and costs.

Usage: python -m mirrorframe.visual_question_audit smoke|all.
Reads raw caches and actual PNGs, recomputes identities and pixel relationships,
and writes engineering checks without accepting labels or scoring answers.
"""
from collections import Counter, defaultdict
import argparse
import hashlib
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
            pixel_digests={}
            for v,meta in c['views'].items():
                assert sha256(meta['image'])==meta['image_sha256']
                with Image.open(meta['image']) as im:
                    assert im.size==size
                    raw=im.convert('RGB').tobytes()
                    pixel_digests[v]=hashlib.sha256(raw).hexdigest()
                    if v in ('C0','T') or meta['fallback']:assert raw==pixels
                    elif raw!=pixels:different[v]+=1
                if meta['fallback']:
                    assert not meta['coordinates'] and not meta['point_positions'] and not meta['edges']
                    assert meta['failure_kind']
                images+=1
            vv=c['views']
            assert set(vv)==set(VARIANTS)
            usable=lambda *names:all(not vv[name]['fallback'] for name in names)
            if usable('T','VT'):assert vv['T']['coordinates']==vv['VT']['coordinates']
            if tool['status']=='ok':
                assert vv['T']['coordinates']==coordinate_text(geometry(tool)) or vv['T']['failure_kind']=='render_failed'
            if usable('V2','VT'):assert vv['V2']['point_positions']==vv['VT']['point_positions']
            if usable('V3','V4'):assert vv['V3']['point_positions']==vv['V4']['point_positions']
            if usable('V2','V3'):assert all(p in vv['V3']['point_positions'] for p in vv['V2']['point_positions'])
            assert all(p in vv['V4']['point_positions'] for edge in vv['V4']['edges'] for p in edge)
            stat=metrics[q['split']]
            for before,after in [('C0','V1'),('V1','V2'),('V2','V3'),('V3','V4')]:
                stat['comparable_pixels:'+before+'->'+after]+=int(usable(before,after))
                stat['changed_pixels:'+before+'->'+after]+=int(usable(before,after) and pixel_digests[before]!=pixel_digests[after])
            assert pixel_digests['C0']==pixel_digests['T']
            if vv['V2']['fallback']==vv['VT']['fallback']:assert pixel_digests['V2']==pixel_digests['VT']
            for variant,meta in vv.items():
                stat['fallback:'+variant]+=int(meta['fallback'])
                stat['render_failure:'+variant]+=int(meta['failure_kind']=='render_failed')
            stat['nonempty_coordinate_observations']+=int(bool(vv['T']['coordinates']))
            stat['unique_executions']+=1
            stat['historical_reused_executions']+=int(c['origin']['historical_cost_not_recharged'])
            if not c['origin']['historical_cost_not_recharged']:
                stat['new_component_calls']+=tool['tool_calls']
                stat['new_tool_seconds']+=tool['elapsed_seconds']
            stat['actual_recorded_component_calls']+=tool['tool_calls']
            stat['render_seconds']+=sum(v['render_seconds'] for v in vv.values())
            stat['materialization_seconds_including_render_and_load']+=c['dispatch_and_render_seconds']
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


def model_audit():
    from .input_variants import parse
    from .trajectory_dialogue import parse_action, first_turn
    protocol,inputs=load()
    inputs={r['question_id']:r for r in inputs if r['pair_id'] in protocol['smoke_pair_ids']}
    records=read_jsonl(ART/'smoke_raw.jsonl')
    identity=json.loads((ART/'smoke_model_execution.json').read_text())
    assert identity['status']=='complete' and len(records)==120
    assert sha256(ART/'smoke_raw.jsonl')==identity['raw_sha256']
    cached={r['question_id']:r for r in read_jsonl(ART/'smoke_question_views.jsonl')}
    seen=set();counts=Counter();cost=Counter()
    for r in records:
        q=inputs[r['question_id']];key=(r['question_id'],r['mode'])
        assert key not in seen;seen.add(key)
        assert q['split']=='new_train' and r['question_version']==q['question_version']
        assert sum(t['raw']['generated_tokens'] for t in r['turns'])<=256
        answer=None;reason=None
        for t in r['turns']:
            assert all(h['role']=='user' for h in t['history'])
            images=[c['image'] for h in t['history'] for c in h['content'] if c['type']=='image']
            texts=[c['text'] for h in t['history'] for c in h['content'] if c['type']=='text']
            assert len(images)==1 and q['question'] in texts[0]
            assert [sha256(p) for p in images]==t['image_sha256']
            if t['kind']=='decision':
                assert t['history']==[first_turn(q['image'],q['question'])]
                action,reason=parse_action(t['raw']['text'])
                answer=action.get('semantic_answer') if action else None
            else:
                view=r['actual_tool']['view'] if t['kind']=='tool_answer' else cached[q['question_id']]['views'][r['mode']]
                coords=view['coordinates']
                assert images==[view['image']] and t['image_sha256']==[view['image_sha256']]
                assert texts[0]==answer_prompt(q['question'],coords)
                answer,reason=parse(t['raw']['text'],'C0')
            for k in ('input_tokens','generated_tokens','visual_tokens','elapsed_seconds','generation_seconds'):
                assert t['raw'][k]>=0;cost[k]+=t['raw'][k]
        assert answer==r['semantic_answer'] and reason==r['parse_error']
        counts['format_errors']+=int(reason is not None)
        counts['records:'+r['mode']]+=1
        counts['autonomous_calls' if r['mode']=='DYNAMIC' else 'specified_calls']+=r['actual_on_demand_invocations']
        if r['actual_tool'] is not None:
            a=r['actual_tool'];tool=a['tool']
            assert tool['query_trace']==adapt(q['question'])
            assert tool['tool_calls']==len(tool['calls'])
            assert sha256(a['view']['image'])==a['view']['image_sha256']
            counts['live_status:'+tool['status']]+=1
            counts['live_component_calls']+=tool['tool_calls']
            cost['live_dispatch_seconds']+=a['dispatch_seconds']
    result=dict(status='passed',counts=dict(counts),cost=dict(cost),
        raw_sha256=identity['raw_sha256'],scope='Fixed new-train engineering smoke, no accuracy scoring',
        evidence_verified=False)
    write_json(ART/'smoke_model_audit.json',result);print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scope',choices=['smoke','all','model'])
    a=p.parse_args();model_audit() if a.scope=='model' else audit(a.scope)
