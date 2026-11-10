"""Prepare fixed final-review sheets without changing automatic tool decisions.

Usage: PYTHONPATH=src python scripts/annotation/prepare_tool_recovery_final_check.py
 --run RUN --out DIRECTORY. Reads the pre-frozen one-per-20 plan, completed raw
and actual views; exports original/marked/detail sheets and pending check records.
No labels, API calls, inferred correctness or fabricated human review.
"""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256


def prepare(run,out,completion=None):
    run=Path(run).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    plan_path=Path('artifacts/tool_recovery_v7/final_check_plan.json');plan=json.loads(plan_path.read_text())
    assert sha256(run/'packet.jsonl')==plan['packet_sha256']
    status=json.loads((run/'report_status.json').read_text());assert status['status']=='complete' and status['sha256']==sha256(run/'decisions.jsonl')
    packet={r['question_id']:r for r in read_jsonl(run/'packet.jsonl')};decisions={r['question_id']:r for r in read_jsonl(run/'decisions.jsonl')};generated={r['question_id']:r for r in read_jsonl(run/'generated.jsonl')}
    if completion:
        completion=Path(completion).resolve();state=json.loads((completion/'run_status.json').read_text())
        assert state['status']=='complete' and sha256(completion/'repairs.jsonl')==state['sha256']
        assert Path(json.loads((completion/'config.json').read_text())['base']).resolve()==run
        for repair in read_jsonl(completion/'repairs.jsonl'):
            q=repair['question_id'];decisions[q]=dict(decisions[q],outcome=repair['outcome'])
            if 'generated' in repair:generated[q]=repair['generated']
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16);records=[];sheets=[]
    for start in range(0,len(plan['groups']),3):
        groups=plan['groups'][start:start+3];sheet=Image.new('RGB',(960,360*len(groups)),'white');draw=ImageDraw.Draw(sheet)
        for offset,group in enumerate(groups):
            q=group['sample'];row=packet[q];g=generated[q];decision=decisions[q]
            assert sha256(row['image'])==row['image_sha256'] and sha256(g['view']['image'])==g['view']['image_sha256']
            with Image.open(row['image']) as original,Image.open(g['view']['image']) as marked:
                original=original.convert('RGB');marked=marked.convert('RGB');detail=marked.copy()
                if g['tool']['status']=='ok':
                    x1,y1,x2,y2=g['tool']['observations']['target_box'];cx=(x1+x2)/2;cy=(y1+y2)/2
                    span=max(60.,4*max(x2-x1,y2-y1));w,h=detail.size
                    detail=detail.crop((max(0,int(cx-span/2)),max(0,int(cy-span/2)),min(w,int(cx+span/2)),min(h,int(cy+span/2))))
                for col,im in enumerate([original,marked,detail]):
                    im.thumbnail((314,314));sheet.paste(im,(col*320,offset*360+40))
            draw.text((4,offset*360+2),f"Group {group['group']:02d} {q} | {decision['outcome']}",font=font,fill='black')
            records.append(dict(group=group['group'],question_id=q,question=row['question'],split=row['split'],automatic_outcome=decision['outcome'],image=row['image'],image_sha256=row['image_sha256'],view=g['view'],sheet=f'sheet_{start//3+1:02d}.jpg',review_status='pending',human_review=None,evidence_verified=False))
        path=out/f'sheet_{start//3+1:02d}.jpg';sheet.save(path,quality=92);sheets.append(dict(path=str(path),sha256=sha256(path)))
    write_jsonl(out/'pending_checks.jsonl',records)
    write_json(out/'manifest.json',dict(plan=str(plan_path.resolve()),plan_sha256=sha256(plan_path),run=str(run),completion=str(completion) if completion else None,sample_count=len(records),sheets=sheets,generated_does_not_mean_reviewed=True,evidence_verified=False))
    print('Prepared',len(records),'pending checks in',len(sheets),'sheets')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);p.add_argument('--completion');a=p.parse_args();prepare(a.run,a.out,a.completion)
