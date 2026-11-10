"""Independently verify and export a completed V5/V6 recovery run and review page.

Usage: PYTHONPATH=src python scripts/annotation/report_tool_recovery_v5.py --out RUN
 --artifacts DIRECTORY. Reads real raw/geometry and publication, exports compact
records and checksums; images stay on NAS. Does not call models or change labels.
"""
import argparse
from collections import Counter
import gzip
import html
import json
import os
from pathlib import Path
import shutil
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.tool_recovery_v5 import selected_tool


def export(out,d):
    out=Path(out).resolve();d=Path(d).resolve();d.mkdir(parents=True,exist_ok=True)
    config=json.loads((out/'config.json').read_text());summary=json.loads((out/'summary.json').read_text())
    is_pose=config.get('version')=='tool_recovery_v7_api_pose'
    is_api=config.get('version') in ('tool_recovery_v6_api','tool_recovery_v7_api_pose')
    rebuild=selected_tool
    if is_api:
        from mirrorframe.api_grounding_recovery import selected_tool as rebuild
        if is_pose:
            from mirrorframe.api_pose_recovery import selected_tool as rebuild
        localizations={r['question_id']:r for r in read_jsonl(out/'localizations.jsonl')}
        assert sha256(out/'localizations.jsonl')==json.loads((out/'candidates_status.json').read_text())['localizations_sha256']
    for p,h in config['bindings'].items():assert sha256(p)==h,p
    rows=read_jsonl(out/'packet.jsonl');cs={r['question_id']:r for r in read_jsonl(out/'candidates.jsonl')};ss={r['question_id']:r for r in read_jsonl(out/'selections.jsonl')};gs={r['question_id']:r for r in read_jsonl(out/'generated.jsonl')};aa={r['question_id']:r for r in read_jsonl(out/'audits.jsonl')};ds=read_jsonl(out/'decisions.jsonl')
    assert len(rows)==len(cs)==len(ss)==len(gs)==len(ds)==config['queries']
    outcomes=Counter();paths=[];from PIL import Image
    for row,decision in zip(rows,ds):
        q=row['question_id'];assert q==decision['question_id']
        assert sha256(row['image'])==row['image_sha256'];assert sha256(cs[q]['sheet'])==cs[q]['sheet_sha256']
        g=gs[q];assert sha256(g['view']['image'])==g['view']['image_sha256']
        choice=ss[q]['result'];chosen=choice.get('value',{}).get('candidate_id') if choice['status']=='ok' else None
        with Image.open(row['image']) as im:
            reconstructed=rebuild(cs[q]['record'],chosen,im.size)
            if is_api:
                if not is_pose:assert ss[q]['attempts']==localizations[q]['attempts']
                for candidate in cs[q]['record']['candidates']:
                    prediction=localizations[q]['result'];assert prediction['status']=='ok' and prediction['value']['supported']
                    scale=lambda b:[float(v)*im.size[i%2]/1000 for i,v in enumerate(b)]
                    if not is_pose:assert candidate['box']==scale(prediction['value']['target_box'])
                    else:
                        owner=cs[q]['record']['owners'][candidate['owner_index']];raw=owner['raw_pose'];indices=candidate['joints']
                        assert candidate['origin']=='rtmw_joint_envelope' and all(raw['scores'][j]>=.5 for j in indices)
                        xx=[raw['points'][j][0] for j in indices];yy=[raw['points'][j][1] for j in indices]
                        kind=cs[q]['record']['kind'];one=kind in ('wrist','ankle','knee','elbow','shoulder')
                        pad=max(3.,(owner['box'][3]-owner['box'][1])*(.02 if one else .012))
                        measured=[max(0,min(xx)-pad),max(0,min(yy)-pad),min(im.width,max(xx)+pad),min(im.height,max(yy)+pad)]
                        assert candidate['box']==measured
                    assert cs[q]['record']['owners'][candidate['owner_index']]['box']==scale(prediction['value']['owner_box'])
            assert g['tool']==reconstructed,'geometry differs from real candidate/pose'
        if g['tool']['status']=='ok':
            a=aa[q]['result'];actual='api_'+a['value']['verdict'] if a['status']=='ok' else 'audit_error'
            if actual=='api_pass':actual='api_passed'
        else:actual=g['tool']['failure_kind']
        assert decision['outcome']==actual
        outcomes[actual]+=1;paths.extend([row['image'],cs[q]['sheet'],g['view']['image']])
    assert dict(outcomes)==summary['outcomes']
    publication=None
    if config['scope']=='full':
        dest=Path('data/annotations/pipeline_1k_tool_recovery_v7_api_pose' if is_pose else 'data/annotations/pipeline_1k_tool_recovery_v6_api' if is_api else 'data/annotations/pipeline_1k_tool_recovery_v5');publication=json.loads((dest/'manifest.json').read_text())
        new=read_jsonl(dest/'observations.jsonl');old={r['question_id']:r for r in read_jsonl('data/annotations/pipeline_1k_v1/observations.jsonl')}
        original_inputs=read_jsonl('data/annotations/pipeline_1k_v1/inputs.jsonl');dec={r['question_id']:r for r in ds}
        assert len(new)==2600 and [r['question_id'] for r in new]==[r['question_id'] for r in original_inputs]
        unchanged=0
        for r in new:
            q=r['question_id']
            if q not in dec:assert r==old[q];unchanged+=1
            elif dec[q]['outcome']=='api_passed':
                assert r['observation']['tool']==gs[q]['tool'] and r['observation']['view']==gs[q]['view'] and r['observation']['status']=='ok'
            else:
                expected=dict(old[q]['observation'],recovery_failure=dec[q]['outcome']);assert r['observation']==expected
        assert unchanged==1826 and sum(r['observation']['status']=='ok' for r in new)==1826+outcomes['api_passed']
        assert sha256(dest/'observations.jsonl')==publication['observations_sha256']
        for field in ['inputs','supervision']:assert sha256(publication[field])==publication[field+'_sha256']
        shutil.copyfile(dest/'manifest.json',d/'publication.json')
    for name in ['config.json','summary.json','packet.jsonl','candidates_status.json','select_status.json','render_status.json','audit_status.json','report_status.json','model_identity.json']:
        shutil.copyfile(out/name,d/name)
    for name in ['candidates.jsonl','selections.jsonl','generated.jsonl','audits.jsonl','decisions.jsonl']+(['localizations.jsonl'] if is_api else []):
        with gzip.open(d/(name+'.gz'),'wb') as f:f.write((out/name).read_bytes())
    write_json(d/'resource_index.json',dict(run=str(out),raw={p.name:dict(sha256=sha256(p),bytes=p.stat().st_size) for p in out.iterdir() if p.is_file()},image_paths=len(paths),storage='Full images/runs NAS only; compact gz raw tracked in Git',evidence_verified=False))
    write_json(d/'independent_audit.json',dict(status='passed',questions=len(rows),outcomes=outcomes,all_geometry_reconstructed=True,all_input_source_and_image_hashes_checked=True,original_success_preserved=1826 if publication else None,publication_verified=bool(publication),evidence_verified=False))
    esc=html.escape
    page=['<!doctype html><meta charset="utf-8"><title>工具修复逐题核验</title><style>body{font-family:sans-serif}article{border:1px solid #bbb;margin:12px;padding:12px}img{max-width:31%;max-height:500px}pre{white-space:pre-wrap}</style><h1>真实候选＋API选择与检查</h1><p>通过仅指API检查通过，不是人工真值或答题增益。拒绝/存疑/失败保留原图回退。依次显示原图、候选图、生成标记（不代表已采用）。</p><select onchange="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.value!==\'all\'&&e.dataset.kind!==this.value)"><option value="all">全部</option>']
    for kind,count in outcomes.items():page.append('<option value="'+esc(kind)+'">'+esc(kind)+' '+str(count)+'</option>')
    page.append('</select>')
    for row,dec in zip(rows,ds):
        q=row['question_id'];page.append('<article data-kind="'+esc(dec['outcome'])+'"><h3>'+esc(q+' '+row['split']+' '+dec['outcome'])+'</h3><p>'+esc(row['question'])+'</p>')
        for path in [row['image'],cs[q]['sheet'],gs[q]['view']['image']]:page.append('<img loading="lazy" src="'+esc(os.path.relpath(Path(path).resolve(),d))+'">')
        page.append('<pre>'+esc(json.dumps({'selection':ss[q]['result'].get('value'),'audit':dec.get('audit'),'outcome':dec['outcome']},ensure_ascii=False,indent=2))+'</pre></article>')
    (d/'review.html').write_text('\n'.join(page));print(json.dumps(dict(questions=len(rows),outcomes=outcomes),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--artifacts',required=True);a=p.parse_args();export(a.out,a.artifacts)
