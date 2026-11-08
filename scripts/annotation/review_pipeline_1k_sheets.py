"""Create coordinate-grid sheets for actual assistant visual annotation review.

Usage: PYTHONPATH=src python scripts/annotation/review_pipeline_1k_sheets.py
--run PROPOSAL_RUN --start 0 --count 6. Reads real proposals/originals; writes
six-source image evidence and index, never decisions or approval flags.
Use --reviewed to render existing explicit decisions for correction verification.
"""
import argparse,json,textwrap
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from mirrorframe.pipeline_1k import ROOT
from mirrorframe.io import read_jsonl,sha256,write_json

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=6);p.add_argument('--reviewed',action='store_true');a=p.parse_args()
 source=ROOT/'assistant_reviews.jsonl' if a.reviewed else Path(a.run)/'proposals.jsonl'
 rows=read_jsonl(source)[a.start:a.start+a.count];inputs={r['sample_id']:r for r in read_jsonl(ROOT/'blind_packet.jsonl')};font=ImageFont.truetype('/root/.local/share/fonts/spatialframe/wqy-microhei.ttc',19)
 cell=720;sheet=Image.new('RGB',(1440,cell*((len(rows)+1)//2)),'white');draw=ImageDraw.Draw(sheet);entries=[]
 for i,r in enumerate(rows):
  x=i%2*cell;y=i//2*cell;item=inputs[r['sample_id']];path=Path('data/mirrorqa_dedup_v1/images')/item['image'];im=Image.open(path).convert('RGB');overlay=ImageDraw.Draw(im)
  for gx in range(0,im.width,50):overlay.line((gx,0,gx,im.height),fill=(170,170,170),width=1);overlay.text((gx+1,2),str(gx),fill='yellow',stroke_width=1,stroke_fill='black')
  for gy in range(0,im.height,50):overlay.line((0,gy,im.width,gy),fill=(170,170,170),width=1);overlay.text((1,gy+2),str(gy),fill='yellow',stroke_width=1,stroke_fill='black')
  for key,color in [('owner_box','blue'),('target_box','orange')]:
   if key in r:overlay.rectangle(r[key],outline=color,width=2)
  for name,pos in r.get('keypoints',{}).items():
   if pos is not None and ('shoulder' in name or 'hip' in name):
    xx,yy=pos;overlay.ellipse((xx-3,yy-3,xx+3,yy+3),fill='lime');overlay.text((xx+3,yy),name,fill='yellow',stroke_width=1,stroke_fill='black')
  im.thumbnail((700,550));sheet.paste(im,(x,y+155))
  title=f'{a.start+i+1} {item["image"]} {item["image_width"]}x{item["image_height"]}\n'+'\n'.join(textwrap.wrap(item['question'],66))+'\n'+'\n'.join(textwrap.wrap(r.get('pair_questions',{}).get('body','unresolved: '+r.get('failure','')),32))
  draw.multiline_text((x+3,y+3),title,font=font,fill='black');entries.append(dict(ordinal=a.start+i+1,sample_id=r['sample_id'],original_sha256=sha256(path)))
 out=Path('artifacts/tool_views/pipeline_1k_v1/inspection');out.mkdir(parents=True,exist_ok=True);file=out/(('reviewed_decisions' if a.reviewed else Path(a.run).name)+f'_{a.start+1:04d}_{a.start+len(rows):04d}.jpg')
 if file.exists():raise FileExistsError('preserve review evidence')
 sheet.save(file,quality=95);write_json(file.with_suffix('.json'),dict(sheet=str(file.resolve()),sha256=sha256(file),source=str(source),source_sha256=sha256(source),reviewed_overlay=a.reviewed,items=entries));print(file.resolve())

if __name__=='__main__':main()
