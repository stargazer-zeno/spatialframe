"""Generate a two-panel MQ185 graphic from the aggregate summary.

python3 -BI scripts/mq185_plot.py RESULTS_JSON NEW_SVG
No per-frame information, packages or image files required.
"""
import json
import sys
from pathlib import Path


def draw(stat):
    source = stat["panels"]
    f = source["173_rgb"]["sections"]
    q = source["174_transfer"]["sections"]
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Local depth corrections in training photographs</title>',
           '<desc>Corrections and regressions against the same camera predictor, split by question category.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(48,49,"SPATIALFRAME    /    MQ185      •      MIRRORQA TRAINING PHOTOS",16,teal,700)
    label(48,98,"Which camera decisions did depth change?",35,ink,700)
    label(48,134,"Counts against the original camera head   /   Fixed 4B fallback   /   Each square is one change",17,muted)
    bar(44,161,1012,293,"white")
    label(67,199,"Full images",22,ink,700)
    for x,txt,col in ((411,"Fixed",teal),(555,"Harmed",red)):
        bar(x,184,16,16,col)
        label(x+25,198,txt,16)
    label(865,198,"Net",16,muted,500,"end")
    label(1027,198,"Correct",16,muted,500,"end")

    def row(y,desc,table,name):
        info = table["comparisons"][name+"-C"]
        a,b = info["gain"][0],info["loss"][0]
        label(68,y,desc,17)
        for j in range(a+b):
            bar(411+j*32,y-16,23,20,teal if j<a else red)
        label(865,y,f"{a-b:+d}",18,ink,700,"end")
        label(1027,y,f'{table["methods"][name]["correct"][0]} / {table["n"]}',18,ink,600,"end")

    row(244,"Clean training",f["eligible"],"D")
    row(283,"Noise training",f["eligible"],"R")
    bar(68,302,959,1,"#d6e3e1")
    for j,(k,t) in enumerate((("person","Person"),("step","Step"),("board","Board"))):
        row(339+40*j,"Noise training   /   "+t,f["category_"+k],"R")
    label(47,497,"Filtered person boxes",22,ink,700)
    row(539,"Clean training",q["eligible"],"D")
    row(579,"Noise training",q["eligible"],"R")
    label(47,628,"On all 18 box questions, noise training, direct ankle depth and the body head agree.",18,ink,600)
    label(47,675,"These counts measure historical question answers. The photographs lack 3D reference labels.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
