"""Render enlarged geometry proposals for explicit second-pass visual review.

Usage: python scripts/annotation/detail_visual_prep.py [--start 1 --end 420].
Reads pending_packet and original pixels; writes four-case review sheets.
These images are review aids only, never runtime inputs or review decisions.
"""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from mirrorframe.io import read_jsonl

KEYS = [side+'_'+part for part in ('shoulder','elbow','wrist','hip','knee','ankle') for side in ('left','right')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=420)
    a=p.parse_args()
    rows=read_jsonl('data/annotations/visual_assistance_prep_v1/pending_packet.jsonl')
    out=Path('artifacts/tool_views/visual_assistance_prep_v1/detail');out.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    for start in range(a.start-1,a.end,4):
        sheet=Image.new('RGB',(1800,1600),'white');d=ImageDraw.Draw(sheet)
        for j,r in enumerate(rows[start:min(start+4,a.end)]):
            x=j%2*900;y=j//2*800
            g=r['reviewed_geometry'];review=r['assistant_review']
            import textwrap
            title=f"{start+j+1}: {review['assistant_disposition']} / identity={review['identity']}"
            d.text((x+5,y+5),title,font=font,fill='black')
            d.multiline_text((x+5,y+30),'\n'.join(textwrap.wrap(r['question'],84)),font=small,fill='black')
            im=Image.open(Path('data/mirrorqa_dedup_v1/images')/r['image']).convert('RGB')
            scale=min(430/im.width,590/im.height)
            orig=im.resize((round(im.width*scale),round(im.height*scale)))
            annotated=orig.copy();ad=ImageDraw.Draw(annotated)
            def box(b):return [v*scale for v in b]
            if g:
                ad.rectangle(box(g['owner_box']),outline='blue',width=2)
                ad.rectangle(box(g['target_box']),outline='orange',width=3)
                for k,name in enumerate(KEYS):
                    point=g['proposed_keypoints'].get(name,{})
                    if point.get('position') is not None:
                        xx,yy=[v*scale for v in point['position']]
                        ad.ellipse((xx-3,yy-3,xx+3,yy+3),fill='lime')
                        ad.text((xx+4,yy-10),str(k),font=font,fill='yellow',stroke_width=1,stroke_fill='black')
            sheet.paste(orig,(x+5,y+100));sheet.paste(annotated,(x+455,y+100))
            d.text((x+5,y+700),'blue=proposed owner orange=assistant target; green=UNVERIFIED pose',font=small,fill='black')
            d.text((x+5,y+722),'0 Lshoulder 1 Rshoulder 2 Lelbow 3 Relbow 4 Lwrist 5 Rwrist',font=small,fill='black')
            d.text((x+5,y+744),'6 Lhip 7 Rhip 8 Lknee 9 Rknee 10 Lankle 11 Rankle',font=small,fill='black')
            d.text((x+5,y+766),f"candidate={g['proposed_pose_candidate'] if g else None}; original={im.size}",font=small,fill='black')
        sheet.save(out/f'{start+1:03d}.jpg',quality=95)
    print(out)

if __name__=='__main__':main()
