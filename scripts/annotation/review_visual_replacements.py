"""Render numbered replacement proposals for a combined explicit visual review.

Usage: python scripts/annotation/review_visual_replacements.py --batch 001.
Reads a frozen replacement packet and its actual raw poses; writes original and
largest-person proposal sheets. Proposal selection is not reviewed ownership.
"""
import argparse
import json
from pathlib import Path
import textwrap
from PIL import Image, ImageDraw, ImageFont
from mirrorframe.io import read_jsonl, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',required=True);a=p.parse_args()
    root=Path('data/annotations/visual_assistance_prep_v1/replacements')/a.batch
    prep=json.loads((root/'preparation.json').read_text());rows=read_jsonl(root/'blind_packet.jsonl')
    raw={r['sample_id']:r for r in read_jsonl(root/'preannotation_predictions.jsonl')}
    out=Path('artifacts/tool_views/visual_assistance_prep_v1/replacements')/a.batch;out.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    keys=[s+'_'+k for k in ('shoulder','elbow','wrist','hip','knee','ankle') for s in ('left','right')]
    index=[]
    for start in range(0,len(rows),4):
        sheet=Image.new('RGB',(1800,1600),'white');d=ImageDraw.Draw(sheet)
        for j,r in enumerate(rows[start:start+4]):
            x=j%2*900;y=j//2*800;ordinal=prep['ordinal_start']+start+j
            d.multiline_text((x+5,y+5),'\n'.join(textwrap.wrap(str(ordinal)+': '+r['question'],80)),font=font,fill='black')
            im=Image.open(Path('data/mirrorqa_dedup_v1/images')/r['image']).convert('RGB')
            scale=min(430/im.width,590/im.height);orig=im.resize((round(im.width*scale),round(im.height*scale)))
            overlay=orig.copy();od=ImageDraw.Draw(overlay)
            poses=raw[r['sample_id']].get('poses',[])
            pose=max(poses,key=lambda p:(p['box'][2]-p['box'][0])*(p['box'][3]-p['box'][1])) if poses else None
            if pose:
                od.rectangle([v*scale for v in pose['box']],outline='blue',width=2)
                for k,key in enumerate(keys):
                    pos=pose['keypoints'].get(key,{}).get('position')
                    if pos is not None:
                        xx,yy=[v*scale for v in pos];od.ellipse((xx-3,yy-3,xx+3,yy+3),fill='lime')
                        od.text((xx+4,yy-10),str(k),font=font,fill='yellow',stroke_width=1,stroke_fill='black')
            sheet.paste(orig,(x+5,y+100));sheet.paste(overlay,(x+455,y+100))
            d.text((x+5,y+700),f"UNREVIEWED largest pose candidate={pose['person_candidate'] if pose else None}; original={im.size}",font=small,fill='black')
            d.text((x+5,y+726),'0 Lshoulder 1 Rshoulder 2 Lelbow 3 Relbow 4 Lwrist 5 Rwrist',font=small,fill='black')
            d.text((x+5,y+752),'6 Lhip 7 Rhip 8 Lknee 9 Rknee 10 Lankle 11 Rankle',font=small,fill='black')
            index.append(dict(index=ordinal,sample_id=r['sample_id'],proposal_candidate=pose['person_candidate'] if pose else None,sheet=str(out/f'{prep["ordinal_start"]+start:03d}.jpg')))
        sheet.save(out/f'{prep["ordinal_start"]+start:03d}.jpg',quality=95)
    write_json(root/'inspection_index.json',index)
    print(out)

if __name__=='__main__':main()
