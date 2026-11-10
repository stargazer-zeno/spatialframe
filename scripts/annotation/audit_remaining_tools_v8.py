"""Independently audit V8 geometry/raw and prepare frozen visual-review sheets.

Usage: PYTHONPATH=src python scripts/annotation/audit_remaining_tools_v8.py
--run RUN --out DIR. No API calls or publication. Exports compact records,
all-question page, hashes and pending one-per-20 visual check sheets.
"""
import argparse,gzip,html,json,os,shutil
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256
from mirrorframe.tool_recovery_v5 import selected_tool


def audit(run,out):
    run=Path(run).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    c=json.loads((run/'config.json').read_text())
    for p,h in c['bindings'].items():assert sha256(p)==h,p
    raw={}
    for phase,name in [('candidates','candidates.jsonl'),('select','selections.jsonl'),('render','generated.jsonl'),('audit','audits.jsonl'),('report','decisions.jsonl')]:
        status=json.loads((run/(phase+'_status.json')).read_text());assert status['status']=='complete' and status['sha256']==sha256(run/name),phase
        rows=read_jsonl(run/name);raw[phase]={r['question_id']:r for r in rows};assert len(raw[phase])==len(rows)
    packet=read_jsonl(run/'packet.jsonl');ids={r['question_id'] for r in packet};assert len(ids)==c['queries']
    for phase in ['candidates','select','render','report']:assert set(raw[phase])==ids
    assert set(raw['audit'])=={q for q,g in raw['render'].items() if g['tool']['status']=='ok'}
    counts=Counter();paths=[]
    for row in packet:
        q=row['question_id'];candidate=raw['candidates'][q];selection=raw['select'][q]['result'];g=raw['render'][q];d=raw['report'][q]
        for p,h in [(row['image'],row['image_sha256']),(candidate['sheet'],candidate['sheet_sha256']),(g['view']['image'],g['view']['image_sha256'])]:assert sha256(p)==h;paths.append(dict(path=p,sha256=h))
        chosen=selection.get('value',{}).get('candidate_id') if selection['status']=='ok' else None
        with Image.open(row['image']) as im:assert selected_tool(candidate['record'],chosen,im.size)==g['tool']
        if g['tool']['status']=='ok':
            a=raw['audit'][q]['result'];expected='api_'+a['value']['verdict'] if a['status']=='ok' else 'audit_error'
            if expected=='api_pass':
                expected='api_passed';assert all(a['value'][k] is True for k in ['owner_ok','target_ok','anchors_ok'])
        else:expected=g['tool']['failure_kind']
        assert d['outcome']==expected;counts[expected]+=1
    assert dict(counts)==json.loads((run/'summary.json').read_text())['outcomes']
    for p in run.glob('*.json'):shutil.copyfile(p,out/p.name)
    for p in run.glob('*.jsonl'):
        with gzip.open(out/(p.name+'.gz'),'wb') as f:f.write(p.read_bytes())
    write_json(out/'independent_audit.json',dict(status='passed',questions=len(packet),outcomes=counts,geometry_rebuilt=True,source_and_view_hashes_verified=True,evidence_verified=False))
    write_json(out/'image_index.json',paths)
    byid={r['question_id']:r for r in packet};groups=json.loads((run/'visual_check_plan.json').read_text())['groups'];records=[];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    for start in range(0,len(groups),3):
        batch=groups[start:start+3];sheet=Image.new('RGB',(960,360*len(batch)),'white');draw=ImageDraw.Draw(sheet)
        for i,grp in enumerate(batch):
            q=grp['sample'];row=byid[q];g=raw['render'][q];d=raw['report'][q]
            with Image.open(row['image']) as a,Image.open(g['view']['image']) as b:
                a=a.convert('RGB');b=b.convert('RGB');detail=b.copy()
                if g['tool']['status']=='ok':
                    x1,y1,x2,y2=g['tool']['observations']['target_box'];cx=(x1+x2)/2;cy=(y1+y2)/2;s=max(80.,4*max(x2-x1,y2-y1));detail=detail.crop((max(0,int(cx-s/2)),max(0,int(cy-s/2)),min(b.width,int(cx+s/2)),min(b.height,int(cy+s/2))))
                for col,im in enumerate([a,b,detail]):im.thumbnail((314,314));sheet.paste(im,(col*320,i*360+40))
            draw.text((4,i*360+2),f'{grp["group"]} {q} | {d["outcome"]}',font=font,fill='black')
            records.append(dict(group=grp['group'],question_id=q,question=row['question'],view=g['view'],automatic_outcome=d['outcome'],review_status='pending',human_review=None,evidence_verified=False))
        sheet.save(out/f'sheet_{start//3+1:02d}.jpg',quality=95)
    write_jsonl(out/'pending_checks.jsonl',records)
    esc=html.escape;page=['<!doctype html><meta charset="utf-8"><title>V8剩余工具修复</title><style>img{max-width:31%;max-height:460px}article{border:1px solid #aaa;padding:12px;margin:12px}</style><h1>V8真实候选和观察（尚待最终验收）</h1><select onchange="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.value!==\'all\'&&e.dataset.kind!==this.value)"><option value="all">全部</option>']
    for k,n in counts.items():page.append('<option value="'+esc(k)+'">'+esc(k)+' '+str(n)+'</option>')
    page.append('</select>')
    for r in packet:
        q=r['question_id'];d=raw['report'][q];page.append('<article data-kind="'+esc(d['outcome'])+'"><h3>'+esc(q+' '+d['outcome'])+'</h3><p>'+esc(r['question'])+'</p>')
        for p in [r['image'],raw['candidates'][q]['sheet'],raw['render'][q]['view']['image']]:page.append('<img loading="lazy" src="'+esc(os.path.relpath(Path(p).resolve(),out))+'">')
        page.append('</article>')
    (out/'review.html').write_text('\n'.join(page));print(dict(counts))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();audit(a.run,a.out)
