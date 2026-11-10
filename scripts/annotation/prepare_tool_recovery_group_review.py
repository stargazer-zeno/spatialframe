"""Prepare full-group visual QC after an error in the frozen one-per-20 sample.

Usage: PYTHONPATH=src python scripts/annotation/prepare_tool_recovery_group_review.py
--run RUN --group N --out DIR. Saves original/view/contact sheets and pending
records without API calls, answer labels, or automatic approval.
"""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256


def prepare(run, group, out):
    run=Path(run).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    plan=Path('artifacts/tool_recovery_v7/final_check_plan.json');g=next(x for x in json.loads(plan.read_text())['groups'] if x['group']==group)
    packet={r['question_id']:r for r in read_jsonl(run/'packet.jsonl')};gen={r['question_id']:r for r in read_jsonl(run/'generated.jsonl')};dec={r['question_id']:r for r in read_jsonl(run/'decisions.jsonl')};records=[]
    for start in range(0,len(g['members']),2):
        ids=g['members'][start:start+2];canvas=Image.new('RGB',(1200,440*len(ids)),'white');draw=ImageDraw.Draw(canvas)
        for offset,q in enumerate(ids):
            row=packet[q];v=gen[q]['view'];assert sha256(row['image'])==row['image_sha256'];assert sha256(v['image'])==v['image_sha256']
            with Image.open(row['image']) as a,Image.open(v['image']) as b:
                a=a.convert('RGB');b=b.convert('RGB');detail=b.copy();tool=gen[q]['tool']
                if tool['status']=='ok':
                    x1,y1,x2,y2=tool['observations']['target_box'];cx=(x1+x2)/2;cy=(y1+y2)/2;span=max(90,4*max(x2-x1,y2-y1));detail=detail.crop((max(0,int(cx-span/2)),max(0,int(cy-span/2)),min(b.width,int(cx+span/2)),min(b.height,int(cy+span/2))))
                for col,im in enumerate([a,b,detail]):im.thumbnail((395,395));canvas.paste(im,(col*400,offset*440+35))
            draw.text((4,offset*440+4),f'{q} | {dec[q]["outcome"]}',fill='black')
            records.append(dict(group=group,question_id=q,question=row['question'],image=row['image'],image_sha256=row['image_sha256'],view=v,automatic_outcome=dec[q]['outcome'],sheet=f'sheet_{start//2+1:02d}.jpg',review_status='pending',human_review=None,evidence_verified=False))
        canvas.save(out/f'sheet_{start//2+1:02d}.jpg',quality=95)
    write_jsonl(out/'pending_checks.jsonl',records);write_json(out/'manifest.json',dict(run=str(run),group=group,plan_sha256=sha256(plan),count=len(records),generated_not_reviewed=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--group',type=int,required=True);p.add_argument('--out',required=True);a=p.parse_args();prepare(a.run,a.group,a.out)
