"""Independently audit and export one bounded technical-completion data version.

Usage: PYTHONPATH=src python scripts/annotation/audit_tool_recovery_completion.py
 --run COMPLETION_RUN --out ARTIFACTS. Verifies eligibility, real geometry,
publication, original-success invariance and physical calls; generates full 774
review page with effective views. No new model calls or labels are produced.
"""
import argparse
from collections import Counter
import gzip
import html
import json
import os
from pathlib import Path
import shutil
from PIL import Image,ImageChops
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from mirrorframe.tool_recovery_v5 import pose_boxes
from mirrorframe.api_pose_recovery import selected_tool
from repair_tool_recovery_technical_failures import eligible,map_owner


def audit(run,out):
    run=Path(run).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);c=json.loads((run/'config.json').read_text());parent=Path(c['base'])
    for p,h in {**c['parent_bindings'],**c['bindings']}.items():assert sha256(p)==h,p
    status=json.loads((run/'run_status.json').read_text());assert status['status']=='complete' and sha256(run/'repairs.jsonl')==status['sha256']
    idx=lambda name:{r['question_id']:r for r in read_jsonl(parent/name)}
    packet=read_jsonl(parent/'packet.jsonl');loc=idx('localizations.jsonl');sel=idx('selections.jsonl');aa=idx('audits.jsonl');can=idx('candidates.jsonl');gg=idx('generated.jsonl');dd=idx('decisions.jsonl')
    base_outcomes={q:d['outcome'] for q,d in dd.items()}
    wanted={r['question_id']:eligible(loc[r['question_id']],sel[r['question_id']],aa.get(r['question_id'])) for r in packet};wanted={q:v for q,v in wanted.items() if v}
    repairs={r['question_id']:r for r in read_jsonl(run/'repairs.jsonl')};assert set(repairs)==set(wanted) and len(repairs)==c['eligible']
    rows={r['question_id']:r for r in packet};calls=[]
    for q,r in repairs.items():
        assert r['technical_failure']==wanted[q] and dd[q]['outcome']!='api_passed'
        stages=Counter(x['stage'] for x in r['new_calls']);assert all(v==1 for v in stages.values()) and set(stages)<={'square_localization','selection','audit'}
        calls.extend(r['new_calls']);row=rows[q];assert sha256(row['image'])==row['image_sha256']
        with Image.open(row['image']) as original:
            original=original.convert('RGB');w,h=original.size
            if r['technical_failure']=='localization_error':
                assert sha256(r['square_image'])==r['square_sha256'];small=original.copy();small.thumbnail((1000,1000));expected=Image.new('RGB',(1000,1000),'white');pad=((1000-small.width)//2,(1000-small.height)//2);expected.paste(small,pad)
                with Image.open(r['square_image']) as actual:assert actual.size==(1000,1000) and ImageChops.difference(expected,actual.convert('RGB')).getbbox() is None
                assert r['transform']==dict(original_size=[w,h],resized_size=list(small.size),padding=list(pad),square_size=[1000,1000])
                if r.get('mapped_owner') is not None:
                    assert r['mapped_owner']==map_owner(r['localization']['value'],r['transform'])
                    record=r['record'];owner=record['owners'][0];assert owner['box']==r['mapped_owner'];raw=owner['raw_pose']
                    parts=pose_boxes(raw['points'],raw['scores'],record['kind'],owner['box'],w,h) if raw else [];parts.sort(key=lambda x:(sum(x['box'][::2]),sum(x['box'][1::2])))
                    assert record['candidates']==[dict(p,id='C%03d'%(i+1),owner_index=0) for i,p in enumerate(parts)]
            elif 'record' in r:assert r['record']==can[q]['record']
            if 'sheet' in r:assert sha256(r['sheet'])==r['sheet_sha256']
            if 'generated' in r:
                g=r['generated'];choice=r.get('selection',sel[q]['result']);chosen=choice.get('value',{}).get('candidate_id') if choice['status']=='ok' else None
                rebuilt=selected_tool(r.get('record',can[q]['record']),chosen,original.size)
                if g['view']['fallback'] and rebuilt['status']=='ok':rebuilt.update(status='unavailable',failure_kind='render_failed')
                assert rebuilt==g['tool'] and sha256(g['view']['image'])==g['view']['image_sha256']
                gg[q]=g
        if r['outcome']=='api_passed':
            assert r['audit']['status']=='ok' and r['audit']['value']['verdict']=='pass' and all(r['audit']['value'][k] is True for k in ('owner_ok','target_ok','anchors_ok'))
        dd[q]=dict(dd[q],outcome=r['outcome'],technical_completion=True)
    dataset=Path('data/annotations/pipeline_1k_tool_recovery_v7_completed');manifest=json.loads((dataset/'manifest.json').read_text());base_path=Path('data/annotations/pipeline_1k_tool_recovery_v7_api_pose');prior=read_jsonl(base_path/'observations.jsonl');final=read_jsonl(dataset/'observations.jsonl');original={r['question_id']:r for r in read_jsonl('data/annotations/pipeline_1k_v1/observations.jsonl')}
    assert sha256(dataset/'observations.jsonl')==manifest['observations_sha256'] and sha256(base_path/'manifest.json')==manifest['base_manifest_sha256'] and sha256(run/'config.json')==manifest['completion_protocol_sha256']
    for field in ('inputs','supervision'):assert sha256(manifest[field])==manifest[field+'_sha256']
    assert len(final)==len(prior)==2600;unchanged_original=0
    for before,after in zip(prior,final):
        q=before['question_id'];assert q==after['question_id']
        if q not in repairs:assert before==after
        else:
            r=repairs[q];assert before['observation']['status']!='ok'
            if r['outcome']=='api_passed':assert after['observation']['status']=='ok' and after['observation']['tool']==r['generated']['tool'] and after['observation']['view']==r['generated']['view']
            else:assert after['observation']==dict(before['observation'],technical_completion_failure=r['outcome'])
        if original[q]['observation']['status']=='ok':assert after==original[q];unchanged_original+=1
    counts=Counter(x['outcome'] for x in dd.values());assert unchanged_original==1826 and sum(counts.values())==774 and counts['api_passed']==manifest['api_passed_recoveries']
    assert sum(x['observation']['status']=='ok' for x in final)==1826+counts['api_passed']
    by_split={s:dict(Counter(dd[r['question_id']]['outcome'] for r in packet if r['split']==s)) for s in ('train','dev','final')}
    stats=dict(status='passed',questions=774,technical_eligible=len(repairs),technical_added=sum(r['outcome']=='api_passed' for r in repairs.values()),effective_outcomes=counts,by_split=by_split,original_success_preserved=1826,
        new_api_requests=len(calls),new_api_reported_tokens=sum(x['response'].get('raw',{}).get('usage',{}).get('total_tokens',0) or 0 for x in calls),new_api_seconds=sum(x['response']['seconds'] for x in calls),missing_usage=sum(not x['response'].get('raw',{}).get('usage') for x in calls),evidence_verified=False)
    write_json(out/'independent_audit.json',stats);write_jsonl(out/'effective_decisions.jsonl',[dd[r['question_id']] for r in packet]);
    with gzip.open(out/'effective_generated.jsonl.gz','wt',encoding='utf-8') as stream:
        for row in packet:stream.write(json.dumps(gg[row['question_id']],ensure_ascii=False)+'\n')
    for name in ['config.json','packet.jsonl','run_status.json','publish_status.json']:shutil.copyfile(run/name,out/name)
    shutil.copyfile(dataset/'manifest.json',out/'publication.json')
    with gzip.open(out/'repairs.jsonl.gz','wb') as f:f.write((run/'repairs.jsonl').read_bytes())
    write_json(out/'resource_index.json',dict(base=str(parent),completion=str(run),files={p.name:dict(sha256=sha256(p),bytes=p.stat().st_size) for p in run.iterdir() if p.is_file()},evidence_verified=False))
    esc=html.escape;page=['<!doctype html><meta charset="utf-8"><title>774题最终工具观察</title><style>body{font-family:sans-serif}article{border:1px solid #aaa;margin:12px;padding:12px}img{max-width:48%;max-height:500px}pre{white-space:pre-wrap}</style><h1>全部774题：原图与本轮生成观察</h1><p>API通过不是人工真值。失败/拒绝仍采用原图回退；下方保留生成图供核查，不能将未通过图当采用结果。</p><select onchange="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.value!==\'all\'&&e.dataset.kind!==this.value)"><option value="all">全部</option>']
    for key,n in counts.items():page.append('<option value="'+esc(key)+'">'+esc(key)+' '+str(n)+'</option>')
    page.append('</select>')
    for row in packet:
        q=row['question_id'];d=dd[q];g=gg[q];page.append('<article data-kind="'+esc(d['outcome'])+'"><h3>'+esc(q+' '+row['split']+' '+d['outcome'])+'</h3><p>'+esc(row['question'])+'</p>')
        for image in [row['image'],g['view']['image']]:page.append('<img loading="lazy" src="'+esc(os.path.relpath(Path(image).resolve(),out))+'">')
        page.append('<pre>'+esc(json.dumps(dict(base_decision=base_outcomes[q],completion=repairs[q]['outcome'] if q in repairs else None),ensure_ascii=False))+'</pre></article>')
    (out/'review.html').write_text('\n'.join(page));print(json.dumps(stats,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();audit(a.run,a.out)
