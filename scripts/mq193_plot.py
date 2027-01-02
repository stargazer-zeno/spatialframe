"""Visualize the absolute baseline gap and participant-level primary changes.

python3 -BI scripts/mq193_plot.py RESULTS_JSON NEW_SVG
Input is the aggregate MQ193 paired report. Output is a self-contained SVG.
"""
import json
import sys
from pathlib import Path


def draw(data):
    if data["order"]!=["C","I","J","T"] or data["primary"]!="LR_reverse":
        raise ValueError("method order")
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Camera order under large reversals</title>',
           '<desc>All thirteen subjects improve with synchronous classification versus independent '
           'classification, yet continuous distance regression is stronger for all thirteen.</desc>',
           '<rect width="1100" height="708" fill="#f8f8f4"/>']
    ink,muted,teal,red,blue = "#132f43","#455e6d","#006d63","#af452d","#3568a2"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,width,height,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>')




    label(43,42,"SPATIALFRAME    /    MQ193      •      ASPSET-510 TRAINING SKELETONS",16,teal,700)
    label(43,91,"Distance regression still wins on camera reversals",32,ink,700)
    label(43,129,"17,647 left–right pairs    /    329 clips    /    each of 13 people held out in turn",19,muted)
    r = data["groups"]["LR_reverse"]
    label(43,188,"Both cameras correct",21,ink,700)
    label(43,218,"Average of participant scores",16,muted)
    for i,(k,name,c) in enumerate((("I","Independent classification",blue),
                                   ("T","Time-shifted classification",muted),
                                   ("J","Synchronous classification",teal),
                                   ("C","Distance regression",ink))):
        y = 267+78*i
        v = r["methods"][k]["macro_pct"]
        label(43,y,name,17,c,700)
        bar(43,y+12,375,17,"#d9e2e4")
        bar(43,y+12,375*v/40,17,c)
        label(435,y+28,f"{v:.2f}%",18,c,700)
    bar(545,169,1,379,"#c6d1d1")
    label(578,188,"Synchronous minus independent",21,ink,700)
    label(578,218,"Per-person change in percentage points",16,muted)
    for i,(_,n,_,a,b,*rest) in enumerate(r["subjects"]):
        v = 100*(b-a)/n
        x = 584+36*i
        bar(x,485-v*63,23,v*63,teal)
        label(x+11,475-v*63,f"{v:.1f}",13,ink,700,"middle")
        label(x+11,512,f"{i+1}",14,muted,400,"middle")
    bar(577,485,472,1,muted)
    label(812,541,"Person",15,muted,400,"middle")
    bar(43,566,1012,1,"#c6d1d1")
    diff = r["changes"]
    vs_i,vs_c = diff["J-I"]["macro_pp"],diff["J-C"]["macro_pp"]
    label(43,613,f"Across people   {vs_i:+.2f} points vs independent classification, "
          f"{vs_c:+.2f} vs regression.",21,ink,700)
    label(43,659,"Each camera sees a single pose. Both answers must be correct. Training projections only.",18,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
