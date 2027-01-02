"""Make a private selection diagnostic after predictions are frozen.

python -B scripts/mq189_sheet.py CACHE CAPTURE MEASURE MEASURE_PIN OUTPUT_PNG
Each row is a time, columns are cameras. Never supplied to a model.
"""
from pathlib import Path
import sys

from PIL import Image, ImageDraw
from mq188_data import array, receipt
from mq188_media import rgb
from mq189_capture import recover
from mq189_measure import code


def sheet(cache,capture,measure,pin,path):
    parent = receipt(measure,pin,code())["capture"]
    rows,photos = recover(cache,capture,parent)
    a = array(measure/"observations.npz")
    canvas = Image.new("RGB",(1540,8*206),"#102435")
    for i,r in enumerate(rows):
        image = Image.fromarray(rgb(*photos[i]))
        band = image.crop((0,720,3840,1680)).resize((768,192),Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(band)
        j = r["choices"]["largest"][0]
        for k,b in enumerate(r["boxes"][1:],1):
            l,t,u,v = b
            draw.rectangle((l/5,t/5-144,u/5,v/5-144),
                           outline="#ff753e" if k==j else "#9eabba",width=2 if k==j else 1)
        for k,color in ((0,"#1effe9"),(2,"#ff753e")):
            for (u,v),ok in zip(a["uv"][k,i],a["joint_ok"][k,i]):
                if ok:
                    x,y = u/5,v/5-144
                    draw.ellipse((x-2,y-2,x+2,y+2),outline=color,width=1)
        x,y = i%2*772,i//2*206
        canvas.paste(band,(x,y+14))
        ImageDraw.Draw(canvas).text((x+4,y),f"View {i+1}  |  cyan reference   orange largest   grey other",fill="white")
    with path.open("xb") as f:
        canvas.save(f,format="PNG")


if __name__=="__main__":
    sheet(*map(Path,sys.argv[1:4]),sys.argv[4],Path(sys.argv[5]))
