"""Contact sheets for assistant inspection, using only preannotations and images."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw
from mirrorframe.io import read_jsonl
p=argparse.ArgumentParser();p.add_argument('--packet',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
rows=sorted(read_jsonl(a.packet),key=lambda r:r['original_index'])
for start in range(0,len(rows),12):
 sheet=Image.new('RGB',(1600,1320),'white');d=ImageDraw.Draw(sheet)
 for j,r in enumerate(rows[start:start+12]):
  im=Image.open(Path('data/mirrorqa_dedup_v1/images')/r['image']).convert('RGB');dr=ImageDraw.Draw(im)
  for key,col in [('owner_box','blue'),('target_box','red')]:
   if r[key]:dr.rectangle(r[key],outline=col,width=max(1,im.width//200))
  for name,point in r['keypoints'].items():
   if point is not None:
    x,y=point;rr=max(2,im.width//180);dr.ellipse((x-rr,y-rr,x+rr,y+rr),fill='lime');dr.text((x+rr,y),name.replace('left_','L_').replace('right_','R_'),fill='yellow')
  im.thumbnail((390,390));x=(j%4)*400;y=(j//4)*440;sheet.paste(im,(x,y+30));d.text((x+5,y+5),f'{r["original_index"]}: {r["identity"]}',fill='black')
 sheet.save(out/f'batch_{start//12:02d}.jpg')
