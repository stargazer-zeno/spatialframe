"""Render blinded originals beside actual automatic observations for assistant review.

Usage: conda run -n spatialframe python scripts/render_query_review_v2.py --out DIR
Reads only the frozen blind packet and original pixels, never labels or predictions.
Produces eight five-source PNG sheets and a hash index; rendering is not review.
"""
import argparse,hashlib
from PIL import Image,ImageDraw
import json,pathlib
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=pathlib.Path,required=True)
args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
r=json.load(open('artifacts/query_opportunity_audit_v1/blind_review.json'))
for start in range(0,40,5):
 sheet=Image.new('RGB',(900,1500),'white'); d=ImageDraw.Draw(sheet)
 for j,x in enumerate(r[start:start+5]):
  p=pathlib.Path('data/mirrorqa_dedup_v1/images')/pathlib.Path(x['image']).name
  im=Image.open(p).convert('RGB'); ov=im.copy(); draw=ImageDraw.Draw(ov); o=x['observations']
  for key,color in [('subject_box','blue'),('target_box','red')]:
   if key in o: draw.rectangle(o[key],outline=color,width=3)
  for a,b in o.get('anonymous_anchors',[]):draw.ellipse((a-3,b-3,a+3,b+3),fill='yellow')
  for k,im2 in enumerate([im,ov]):
   im2.thumbnail((440,270));sheet.paste(im2,(k*450,j*300+25))
  d.text((5,j*300+5),x['review_id']+' ORIGINAL | AUTO '+x['tool_status'],fill='black')
 sheet.save(args.out/('%02d.png'%start))

(args.out/'index.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.out.glob('*.png')},indent=2)+'\n')
