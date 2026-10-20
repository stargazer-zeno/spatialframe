"""Render hash-addressed reviewed overlays, separate from runtime tool images.

Usage: python scripts/annotation/render_visual_reviewed.py [--indices 1,2,3,4].
Reads compiled explicit review geometry and original pixels. Writes lossless
review-only overlays and optional four-case audit sheets; creates no evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from mirrorframe.io import read_jsonl, write_json, sha256

ROOT=Path('artifacts/tool_views/visual_assistance_prep_v1/reviewed')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--indices',action='append');a=p.parse_args()
    rows=read_jsonl('data/annotations/visual_assistance_prep_v1/pending_packet.jsonl')
    ROOT.mkdir(parents=True,exist_ok=True);index=[]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    for n,r in enumerate(rows,1):
        decision=r['assistant_geometry_review'];digest=hashlib.sha256(json.dumps(decision,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        out=ROOT/(r['sample_id']+'_'+digest[:16]+'.png')
        if not out.exists():
            im=Image.open(Path('data/mirrorqa_dedup_v1/images')/r['image']).convert('RGB')
            scale=max(1,600/max(im.size));im=im.resize((round(im.width*scale),round(im.height*scale)));d=ImageDraw.Draw(im)
            if decision['status']=='verified':
                for key,color in [('owner_box','blue'),('target_box','orange')]:d.rectangle([v*scale for v in decision[key]],outline=color,width=3)
                keys=list(decision['keypoints'])
                for k,name in enumerate(keys):
                    point=decision['keypoints'][name]
                    if point['available']:
                        x,y=[v*scale for v in point['position']];d.ellipse((x-3,y-3,x+3,y+3),fill='lime')
                        d.text((x+4,y-12),str(k),fill='yellow',font=font,stroke_width=1,stroke_fill='black')
            im.save(out)
        index.append(dict(index=n,sample_id=r['sample_id'],image=str(out),image_sha256=sha256(out),decision_sha256=digest,review_only=True))
    write_json('artifacts/visual_assistance_prep_v1/reviewed_images.json',index)
    for indices in a.indices or []:
        wanted=[int(v) for v in indices.split(',')]
        sheet=Image.new('RGB',(1800,800*((len(wanted)+1)//2)),'white');d=ImageDraw.Draw(sheet)
        import textwrap
        for j,n in enumerate(wanted):
            r=rows[n-1];x=j%2*900;y=j//2*800
            d.multiline_text((x+5,y+5),'\n'.join(textwrap.wrap(str(n)+': '+r['question'],90)),font=font,fill='black')
            for q,path in enumerate([Path('data/mirrorqa_dedup_v1/images')/r['image'],Path(index[n-1]['image'])]):
                im=Image.open(path).convert('RGB');im.thumbnail((430,610));sheet.paste(im,(x+5+q*450,y+100))
            d.text((x+5,y+730),'REVIEW ONLY: 0/1 shoulder 2/3 elbow 4/5 wrist 6/7 hip 8/9 knee 10/11 ankle; even L odd R',font=font,fill='black')
        out=ROOT/('audit_'+indices.replace(',','_')+'_'+sha256('data/annotations/visual_assistance_prep_v1/assistant_geometry_review.jsonl')[:12]+'.jpg');sheet.save(out,quality=95);print(out)
    print('Rendered',len(index),'review-only overlays')

if __name__=='__main__':main()
