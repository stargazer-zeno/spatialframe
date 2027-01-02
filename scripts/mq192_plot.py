"""Plot predeclared largest-box paired hits, including all spatial controls.

python3 -BI scripts/mq192_plot.py RESULTS_JSON NEW_SVG
The two panels use the same percentage scale with raw counts displayed.
"""
import json
import sys
from pathlib import Path


def draw(data):
    if data["guide"]["methods"]!=["main","half","inside","line","plus","minus"]:
        raise ValueError("methods")
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Along the shin and beside it</title>',
           '<desc>Seven points give 46 paired hits overall. The primary window, two inner '
           'points and the seven points give four hits each on 13 reversals.</desc>',
           '<rect width="1100" height="708" fill="#f8f8f4"/>']
    ink,muted,teal,red,blue = "#132f43","#455e6d","#006d63","#af452d","#3568a2"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,width,height,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>')



    label(44,42,"SPATIALFRAME    /    MQ192      •      ASPSET-510 TRAINING VIDEO",16,teal,700)
    label(44,92,"Seven points help overall but tie on reversals",34,ink,700)
    label(44,130,"Largest person box. Each hit requires the correct foot order in both cameras.",20,muted)
    names = ["Pose only","Joint ends, 22 px","Joint ends, 11 px","Two inner points",
             "Seven points on shin","Parallel line +45 px","Parallel line −45 px"]
    colors = [ink,blue,blue,blue,teal,muted,muted]
    label(44,185,"DEPTH INPUT",15,muted,700)
    for i,(name,c) in enumerate(zip(names,colors)):
        y = 221+46*i
        if i==4:
            bar(30,y-24,1035,43,"#e0efeb")
        label(44,y+5,name,18,c,700 if i in (0,4) else 400)
    groups = data["routes"]["largest"]["groups"]
    for x,k,title in [(301,"all","All paired times"),(699,"reverse","Strong reversals")]:
        v = groups[k]
        n = v["n"]
        label(x,185,f"{title}  /  n = {n}",19,ink,700)
        for i,count in enumerate([v["C"],*v["D"]]):
            y = 221+46*i
            bar(x,y-11,255,18,"#d8e1e3")
            bar(x,y-11,255*count/n,18,colors[i])
            label(x+278,y+5,str(count),19,colors[i],700)
    bar(44,537,1012,1,"#c6d1d1")
    m = groups["all"]["matched"][2]
    label(44,577,"On the same available legs",20,ink,700)
    label(44,612,f"Two inner points and seven points tie at {m[0]}/{groups['all']['n']} paired hits.",20,teal,700)
    label(44,665,"Two people, 11 clips. All 13 strong reversals come from one person. Missing answers count as errors.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
