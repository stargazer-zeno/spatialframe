"""Generate a two-panel MQ182 graphic from the aggregate summary.

python3 -BI scripts/mq182_plot.py RESULTS_JSON NEW_SVG
No per-frame information, packages or image files required.
"""
import json
import sys
from pathlib import Path


def draw(stat):
    a = stat["groups"]["LR_reverse"]
    n = a["n"]
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Two local leg signs and the ambiguity of depth</title>',
           '<desc>Resolution for each true cue setting and risk of incorrect local signs.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(46,51,"SPATIALFRAME    /    MQ182       •       ASPset-510 TRAINING GEOMETRY",16,teal,700)
    label(46,103,"How much do knee-to-ankle depth signs tell us?",35,ink,700)
    label(46,144,f"{n:,} camera pairs with reversed depth order. Both views are solved independently.",19,muted)
    bar(45,181,1010,349,"white")
    bar(560,206,1,302,"#ccd7d7")
    label(68,227,"Both orders resolved in both views",22,ink,700)
    label(68,259,"True pose retained   /   Exact local signs",16,muted)
    for i,key in enumerate(("none","left","right","both")):
        value = a["conditions"][key]["pair"]["resolved"]/n
        y = 298+55*i
        label(68,y+16,("No signs","Left leg","Right leg","Both legs")[i],17)
        bar(184,y,248,20,"#e2e9e6")
        bar(184,y,value*248,20,teal if i else muted)
        label(533,y+17,f"{100*value:.2f}%",19,ink,700,"end")
    label(588,227,"Unique but incorrect orders",22,ink,700)
    label(588,259,"Share of all pairs   /   Independent sign flips",16,muted)
    for i,r in enumerate(stat["noise"]["expected"]):
        y = 292+44*i
        label(588,y+16,f'{100*r["bit_flip"]:.0f}% flips',16)
        bar(699,y,238,18,"#f2e9e3")
        bar(699,y,238*r["definite_wrong"]/.3,18,red)
        label(1028,y+16,f'{100*r["definite_wrong"]:.2f}%',18,red,700,"end")
    label(184,512,"0",13,muted)
    label(432,512,"100%",13,muted,400,"end")
    label(699,512,"0",13,muted)
    label(937,512,"30%",13,muted,400,"end")
    label(46,581,"A conditional geometry bound",22,ink,700)
    label(46,621,"Knees, leg lengths, body axis and camera calibration are known. Candidate ankles share",18,muted)
    label(46,650,"the same image coordinates. Signs are supplied per leg and per view. Simulated flips",18,muted)
    label(46,679,"illustrate sensitivity. Actual error rates on photographs remain unknown.",18,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
