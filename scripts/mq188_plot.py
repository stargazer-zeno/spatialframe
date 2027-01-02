"""Generate a two-panel MQ188 graphic from the aggregate summary.

python3 -BI scripts/mq188_plot.py RESULTS_JSON NEW_SVG
No per-frame information, packages or image files required.
"""
import json
import sys
from pathlib import Path


def draw(stat):
    chans = stat["diagnostics"]
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Depth sign agreement in a two-camera video pilot</title>',
           '<desc>Pilot data by person. The reversal group has only one participant.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    if stat["phase"]!="pilot":
        raise ValueError("pilot figure only")
    label(48,48,"SPATIALFRAME    /    MQ188       •       ASPSET-510 TRAINING VIDEO",16,teal,700)
    label(48,98,"Do stable leg signs help a second person?",35,ink,700)
    label(48,136,"Two pilot participants   /   11 clips   /   68 time points   /   Known joint locations",18,muted)
    bar(44,160,1012,222,"white")
    label(67,197,"Within each camera view",19,ink,700)
    for x,txt,color in ((407,"Both correct",teal),(595,"One error","#d8a64e"),
                        (747,"Both wrong",red),(913,"Missing","#bad0d6")):
        bar(x,182,16,16,color)
        label(x+22,197,txt,16)
    for i in range(2):
        z = chans[str(i)]["main"]["total"]
        label(68,247+55*i,f'Person {i+1}   /   {z["views"]} views',16)
        x = 280
        for k,color in ((z["correct"],teal),(z["left_only"]+z["right_only"],"#d8a64e"),
                        (z["double"],red),(z["views"]-z["stable"],"#bad0d6")):
            w = 740*k/z["views"]
            bar(x,224+55*i,w,33,color)
            if w:
                label(x+w/2,247+55*i,str(k),17,ink if color in ("#bad0d6","#d8a64e") else "white",700,"middle")
            x += w
    label(68,353,"Both signs passed the reflection check in all 16 new views. In eight, both signs were wrong.",17,muted)
    label(48,428,"Paired camera judgments correct",23,ink,700)
    for x,t in ((48,"Participant and group"),(553,"2D pose"),(818,"+ measured signs"),(1032,"+ reference signs")):
        label(x,475,t,17,muted,600,"start" if x==48 else "end")
    for i,(person,key) in enumerate(((0,"all"),(1,"all"),(0,"reverse"),(1,"reverse"))):
        r = stat[key]["per_person"][str(person)]
        y = 516+36*i
        desc = "all times" if key=="all" else "strong reversal"
        label(48,y,f"Person {person+1}   /   {desc}",18)
        for x,j in ((553,0),(818,1),(1032,10)):
            label(x,y,f'{r["both"][j]} / {r["times"]}' if r["times"] else "no cases",17,ink,600,"end")
    label(48,680,"Reference depth is diagnostic only. The new clips add no strong reversals.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
