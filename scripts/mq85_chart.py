"""Draw the MQ85 name-swap stability from aggregate JSON.

python3 -BI scripts/mq85_chart.py RESULTS_JSON NEW_SVG
"""
import argparse
import json
from pathlib import Path


def run(results,out):
    data = json.loads(results.read_text())["panels"]
    navy,teal,orange,grey = "#112f42","#086c63","#b04c18","#4e6672"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="540" viewBox="0 0 980 540">',
             '<title>MQ85 correct, changed and consistently wrong decisions under renaming.</title>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def rect(x,y,w,h,c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x,y,s,size=16,c=navy,b=False,align="start"):
        weight = 700 if b else 400
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{c}" text-anchor="{align}">{s}</text>')

    rect(0,0,980,540,"#f8faf9")
    text(32,37,"SPATIALFRAME    /    MQ85     •     TRAINING RECORDS",14,teal,True)
    text(32,82,"What happens when the hands trade names?",31,navy,True)
    text(32,115,"Each assignment uses both color orders. Bars cover the same dual-candidate photos per panel.",16,grey)
    colors=[teal, "#d4a044", "#ad5138", "#a3b0bd"]
    labels=["Correct twice", "Changed", "Wrong twice", "Tied"]
    for x,l,c in zip((32,218,360,535),labels,colors):
        rect(x,148,14,14,c)
        text(x+21,161,l,15,navy,True)
    text(770,161,"Counts in legend order",15,grey,True)
    for j,(p,label,k) in enumerate((("mirror","MirrorQA","q4"), ("mirror","MirrorQA","q8"),
                                    ("transfer","HICO transfer","q4"), ("transfer","HICO transfer","q8"))):
        row=data[p][k]["stability"]["NR"]
        y=204+j*64
        text(32,y+6,label,17,navy,True)
        text(180,y+6,k[1]+"B",16,grey,True)
        values=[row[n] for n in ("both","flips","both_wrong","tied")]
        x=235
        for v,c in zip(values,colors):
            w=500*v/row["n"]
            rect(x,y-14,w,28,c)
            x+=w
        for i,v in enumerate(values):
            text(793+i*45,y+6,str(v),17,navy,True,"middle")
    text(32,466,"Changing a final answer requires both names to give different non-tied choices.",16,grey)
    text(32,497,"Averaging two naming assignments cannot repair an error shared by both.",16,navy,True)
    parts.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(parts)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=2, type=Path)
    run(*parser.parse_args().paths)
