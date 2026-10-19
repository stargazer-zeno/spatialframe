"""Generate answer-blind inspection sheets for the visual preparation batch.

Usage: python scripts/annotation/review_visual_prep.py --run RUN [--batch DIR].
Inputs frozen English questions/originals and real proposal records; outputs
original/pose side-by-side sheets plus an ordinal-to-ID index. Does not infer
answers, write decisions, or set human/assistant review flags.
"""
import argparse
import json
from pathlib import Path
import textwrap
from PIL import Image,ImageDraw,ImageFont
from mirrorframe.io import read_jsonl,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--batch',default='data/annotations/visual_assistance_prep_v1');a=p.parse_args()
    batch=Path(a.batch);rows=read_jsonl(batch/'blind_packet.jsonl');raw={r['sample_id']:r for r in read_jsonl(Path(a.run)/'predictions.jsonl')}
    if set(raw)!={r['sample_id'] for r in rows}:raise ValueError('complete preannotation required')
    out=Path('artifacts/tool_views')/batch.name/'inspection';out.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    index=[]
    for start in range(0,len(rows),6):
        sheet=Image.new('RGB',(1800,1800),'white');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(rows[start:start+6]):
            x=(j%2)*900;y=(j//2)*600
            draw.multiline_text((x+5,y+4),'\n'.join(textwrap.wrap(f'{start+j+1}. '+r['question'],85)),font=font,fill='black')
            im=Image.open(Path('data/mirrorqa_dedup_v1/images')/r['image']).convert('RGB');overlay=im.copy();d=ImageDraw.Draw(overlay)
            for pose in raw[r['sample_id']].get('poses',[]):
                b=pose['box'];d.rectangle(b,outline='blue',width=2);d.text((b[0],b[1]),'P'+str(pose['person_candidate']),fill='white',stroke_width=1,stroke_fill='black')
                for name,kp in pose['keypoints'].items():
                    if kp['position'] is not None:
                        xx,yy=kp['position'];d.ellipse((xx-2,yy-2,xx+2,yy+2),fill='lime')
                        d.text((xx+2,yy),name[:1]+name.split('_')[1][:2],fill='yellow',stroke_width=1,stroke_fill='black')
            for k,pic in enumerate([im,overlay]):
                pic.thumbnail((440,490));sheet.paste(pic,(x+5+k*450,y+90))
            draw.text((x+5,y+578),f'{im.width}x{im.height} original / automatic proposals (not reviewed)',font=font,fill='black')
            index.append(dict(index=start+j+1,sample_id=r['sample_id'],question=r['question'],sheet=str(out/f'{start//6+1:03d}.jpg')))
        sheet.save(out/f'{start//6+1:03d}.jpg',quality=95)
    write_json(batch/'inspection_index.json',dict(predictions_sha256=sha256(Path(a.run)/'predictions.jsonl'),items=index))
    print(out,flush=True)

if __name__=='__main__':main()
