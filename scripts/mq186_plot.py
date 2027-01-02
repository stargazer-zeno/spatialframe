"""Generate a two-panel MQ186 graphic from the aggregate summary.

python3 -BI scripts/mq186_plot.py RESULTS_JSON NEW_SVG
No per-frame information, packages or image files required.
"""
import json
import sys
from pathlib import Path


def draw(stat):
    chans = stat["channels"]
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Depth sign agreement in a two-camera video pilot</title>',
           '<desc>Reflection-stable errors are common, especially in the right view.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(48,48,"SPATIALFRAME    /    MQ186       •       ASPSET-510 TRAINING VIDEO",16,teal,700)
    label(48,98,"Stable depth signs can still be wrong",36,ink,700)
    label(48,137,"One clip   /   4 time points   /   2 cameras   /   Reference joint projections",18,muted)
    bar(44,161,1012,248,"white")
    label(67,200,"Ankle relative to knee",20,ink,700)
    for x,txt,color in ((430,"Correct",teal),(610,"Wrong",red),(780,"Missing","#b7c7ce")):
        bar(x,184,16,16,color)
        label(x+25,199,txt,16)
    for i,(key,desc) in enumerate((("original","Original only"),("stable","After reflection check"),
                                   ("left_view","   Left camera"),("right_view","   Right camera"))):
        y = 229+45*i
        label(67,y+18,desc,17)
        z = chans[key]
        x = 321
        for k,color in (("correct",teal),("wrong",red),("missing","#b7c7ce")):
            for _ in range(z[k]):
                bar(x,y,31,22,color)
                x += 35
        label(1026,y+18,f'{z["correct"]} / {z["total"]} correct',16,ink,600,"end")
    label(47,452,"Which ankle is nearer the camera?",22,ink,700)
    for x,txt in ((48,"Prediction"),(528,"One view"),(764,"Both views"),(1028,"Both + body")):
        label(x,493,txt,16,muted,600,"start" if x==48 else "end")
    all_rows = stat["group"]["all"]
    for i,(name,desc) in enumerate((("C","Pose only"),("D","Pose + measured signs"),
                                   ("A","Direct ankle depth"),("OracleD","Pose + reference signs"))):
        y = 524+34*i
        label(48,y,desc,17)
        for x,key,n in ((528,"single",8),(764,"both",4),(1028,"joint",4)):
            v = all_rows[key][stat["methods"].index(name)]
            label(x,y,f"{v} / {n}",17,ink,600,"end")
    label(48,680,"No time point met the strong-margin criterion. This clip cannot establish a reversal effect.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
