"""Generate a two-panel MQ183 graphic from the aggregate summary.

python3 -BI scripts/mq182_plot.py RESULTS_JSON NEW_SVG
No per-frame information, packages or image files required.
"""
import json
import sys
from pathlib import Path


def draw(stat):
    a = stat["full"]
    n = a["n"]
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Repeatability of knee-to-ankle order under reflection</title>',
           '<desc>Matched and mismatched joint agreement, with sampling sensitivity.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(48,50,"SPATIALFRAME    /    MQ183       •       MIRRORQA TRAINING PHOTOS",16,teal,700)
    label(48,101,"Do both knee-to-ankle signs survive reflection?",35,ink,700)
    label(48,140,"Full images   /   67 questions, 54 historical groups   /   Same pose and depth estimator",18,muted)
    bar(44,169,1012,215,"white")
    label(68,205,"Agreement on both legs",21,ink,700)
    label(1018,205,"95% group bootstrap",15,muted,400,"end")
    m = a["measurements"]
    p = 100*m["main"]["both"]/n
    ctl = a["controls"]["all"]
    for j,(name,value) in enumerate((("Matched photo",p),("Cross-group control",100*ctl["expected_count"]/n))):
        y = 236+58*j
        label(69,y+17,name)
        bar(308,y,590,22,"#e4e9e7")
        bar(308,y,value*5.9,22,teal if j==0 else muted)
        label(1018,y+19,f"{value:.2f}%",21,ink,700,"end")
    for edge in a["interval"]:
        bar(307+edge*5.9,229,2,36,ink)
    bar(308+a["interval"][0]*5.9,246,5.9*(a["interval"][1]-a["interval"][0]),2,ink)
    lo,hi = ctl["interval_pp"]
    label(69,359,f'Matched minus control   +{ctl["difference_pp"]:.2f} points    (95% interval   {lo:.2f} to {hi:.2f})',17,muted,600)
    label(48,431,"Which signs survive a change of measurement?",23,ink,700)
    for i,(color,desc,x) in enumerate(((teal,"Same pair",306),("#bd6627","Changed pair",491),("#a6b7c2","Newly available",703))):
        bar(x,456,15,15,color)
        label(x+24,469,desc,15)
    label(1018,469,"Stable",16,muted,400,"end")
    for j,key in enumerate(("main","half","double","inset")):
        r = m[key]
        label(48,507+37*j,("Original window","Half radius","Double radius","Move inward")[j],17)
        x = 307
        y = 491+j*37
        bar(x,y,590,19,"#e1e5e2")
        for val,col in zip(("retained","changed_while_both","added"),(teal,"#bd6627","#a6b7c2")):
            w = 590*r[val]/n
            bar(x,y,w,19,col)
            x += w
        label(1018,y+16,f'{r["both"]} / {n}',18,ink,700,"end")
    label(48,671,"Agreement measures stability. These photos have no verified knee-to-ankle depth labels.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
