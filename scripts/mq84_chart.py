"""Draw the MQ84 contrasts among pre-action prompts from aggregate JSON.

python3 -BI scripts/mq84_chart.py RESULTS_JSON NEW_SVG
"""
import argparse
import json
from pathlib import Path


def run(results,out):
    data = json.loads(results.read_text())["panels"]
    navy,teal,orange,grey = "#112f42","#086c63","#b04c18","#4e6672"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="618" viewBox="0 0 980 618">',
             '<title>MQ84 paired accuracy differences vs early identity input at fixed visual cost.</title>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def rect(x,y,w,h,c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x,y,s,size=16,c=navy,b=False,align="start"):
        weight = 700 if b else 400
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{c}" text-anchor="{align}">{s}</text>')

    rect(0,0,980,618,"#f8faf9")
    text(36,37,"SPATIALFRAME    /    MQ84     •     TRAINING RECORDS",14,teal,True)
    text(36,83,"Does naming the hands change accuracy?",32,navy,True)
    text(36,117,"All comparisons use identical marked photos, two color orders and the same final decoder.",17,grey)
    text(36,165,"Panel",15,grey,True)
    text(260,165,"Alternative",15,grey,True)
    text(463,165,"Accuracy difference vs. early labels",15,grey,True)
    text(843,165,"Net (pp)",15,grey,True,"middle")
    text(925,165,"Changed",15,grey,True,"middle")
    rows = [(name,title,key) for name,title in (("mirror","MirrorQA"),("transfer","HICO transfer"))
            for key in ("q4","q8")]
    bound = max(abs(v) for name,_,key in rows for arm in ("LE","NE")
                for v in data[name][key]["contrasts"][arm]["ci"])
    limit = 2*int(bound/2+1)

    def x(v):
        return 615+165*v/limit

    for value in (-limit,-limit//2,0,limit//2,limit):
        color = "#82939e" if value==0 else "#dce5e8"
        rect(x(value),187,1,320,color)
        text(x(value),531,str(value),13,grey,False,"middle")
    for i,(name,title,key) in enumerate(rows):
        y=212+i*83
        text(36,y+16,title,17,navy,True)
        text(196,y+16,key[1]+"B",16,grey,True)
        for j,(pair,label,color) in enumerate((("LE","Anonymous",teal),("NE","Alpha / beta",orange))):
            loc=y+j*29
            d=data[name][key]["contrasts"][pair]
            lo,hi=map(x,d["ci"])
            text(260,loc+4,label,16,color,True)
            rect(lo,loc-1,hi-lo,2,color)
            rect(x(d["pp"])-5,loc-5,10,10,color)
            text(843,loc+5,f'{d["pp"]:+.2f}',16,color,True,"middle")
            text(925,loc+5,str(d["changed"]),16,navy,False,"middle")
    text(36,570,"Squares show paired changes in percentage points. Lines show 95% group bootstrap intervals.",16,grey)
    text(36,596,"Positive differences favor the alternative. The last column counts answers that changed.",16,grey)
    parts.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(parts)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=2, type=Path)
    run(*parser.parse_args().paths)
