"""Draw the paired effect of measured versus fixed candidate order from aggregate JSON.

python3 -BI scripts/mq83_chart.py RESULTS_JSON NEW_SVG
"""
import argparse
import json
from pathlib import Path


def run(results,out):
    data = json.loads(results.read_text())["panels"]
    navy,teal,orange,grey = "#112f42","#086c63","#b04c18","#4e6672"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="568" viewBox="0 0 980 568">',
             '<title>MQ83 measured vs constant mapping on training panels. Bars show net gains and lines give clustered intervals.</title>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def rect(x,y,w,h,c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x,y,s,size=16,c=navy,b=False,align="start"):
        weight = 700 if b else 400
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{c}" text-anchor="{align}">{s}</text>')

    rect(0,0,980,568,"#f8faf9")
    text(35,37,"SPATIALFRAME    /    MQ83     •     TRAINING RECORDS",14,teal,True)
    text(35,83,"Does the hand order in each photo matter?",33,navy,True)
    text(35,118,"Change in accuracy vs. always assigning the right hand to screen-left.",18,grey)
    text(35,166,"Panel",15,grey,True)
    text(308,166,"Change in percentage points",15,grey,True)
    text(829,166,"Fixed",15,grey,True,"middle")
    text(913,166,"Broken",15,grey,True,"middle")

    def axis(x):
        return 367+10*x
    for tick in range(-5,36,5):
        x=axis(tick)
        col="#78909b" if tick==0 else "#dce5e8"
        rect(x,188,1,298,col)
        text(x,506,str(tick),13,grey,False,"middle")
    for j,(name,title) in enumerate((("mirror","MirrorQA"),("transfer","HICO transfer"),("source","HICO source"))):
        for i,key in enumerate(("q4","q8")):
            row=data[name][key]
            delta=row["contrasts"]["common"]
            y=211+j*102+i*43
            color=teal if delta["ci"][0]>0 else orange
            text(35,y+6,title,17,navy,True)
            text(197,y+6,"4B" if not i else "8B",16,grey,True)
            rect(axis(0),y-9,10*delta["pp"],18,color)
            lo,hi=map(axis,delta["ci"])
            rect(lo,y-1,hi-lo,2,navy)
            for x in (lo,hi):
                rect(x-1,y-5,2,10,navy)
            text(hi+9,y+5,f'{delta["pp"]:+.1f}',14,color,True)
            text(829,y+6,str(delta["gain"]),18,teal,True,"middle")
            text(913,y+6,str(delta["harm"]),18,orange,True,"middle")
    text(35,548,"Lines show 95% group bootstrap intervals. Pairs use the same action. Fallbacks never change.",16,grey)
    parts.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(parts)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=2, type=Path)
    run(*parser.parse_args().paths)
