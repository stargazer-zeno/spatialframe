"""Generate a two-panel MQ187 graphic from the aggregate summary.

python3 -BI scripts/mq187_plot.py RESULTS_JSON NEW_SVG
No per-frame information, packages or image files required.
"""
import json
import sys
from pathlib import Path


def draw(stat):
    chans = stat["coupled"]
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Depth sign agreement in a two-camera video pilot</title>',
           '<desc>Two-leg errors by sampling window and paired camera accuracy by reference group.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(48,48,"SPATIALFRAME    /    MQ187       •       ASPSET-510 TRAINING VIDEO",16,teal,700)
    label(48,98,"Does local depth help both camera views?",36,ink,700)
    label(48,137,"One participant   /   8 clips   /   56 time points   /   Reference joint projections",18,muted)
    bar(44,161,1012,235,"white")
    label(67,198,"Knee to ankle depth signs",20,ink,700)
    for x,txt,color in ((421,"Both correct",teal),(603,"One error","#d8a64e"),
                        (747,"Both wrong",red),(913,"Missing","#bad0d6")):
        bar(x,183,16,16,color)
        label(x+22,198,txt,16)
    for i,(key,desc) in enumerate((("main","Main  •  22 px"),("half","Half  •  11 px"))):
        y = 225+55*i
        label(67,y+22,desc,17)
        z = chans[key]["total"]
        x = 240
        for k,color in ((z["correct"],teal),(z["left_only"]+z["right_only"],"#d8a64e"),
                        (z["double"],red),(z["views"]-z["stable"],"#bad0d6")):
            w = 780*k/z["views"]
            bar(x,y,w,31,color)
            if w>31:
                label(x+w/2,y+22,str(k),17,ink if color in ("#bad0d6","#d8a64e") else "white",700,"middle")
            x += w
    z = chans["main"]
    e = z["conditional_expected"]
    expected = f"{e:.1f}" if e is not None else "n/a"
    label(67,361,f'Main window, both signs stable   /   {z["total"]["double"]} double errors vs {expected} expected under conditional independence',16,muted)
    label(48,443,"Both camera judgments correct at the same time point",22,ink,700)
    for x,txt in ((48,"Inputs"),(570,"Reversal"),(798,"Same order"),(1028,"All")):
        label(x,484,txt,16,muted,600,"start" if x==48 else "end")
    for i,(name,desc) in enumerate((("C","2D pose"),("D","Pose + measured signs"),
                                   ("A","Direct ankle depth"),("OracleD","Pose + reference signs"))):
        y = 518+35*i
        label(48,y,desc,17)
        for x,key in ((570,"reverse"),(798,"same"),(1028,"all")):
            z = stat["group"][key]
            v = z["both"][stat["methods"].index(name)]
            label(x,y,f'{v} / {z["times"]}' if z["times"] else "n/a",17,ink,600,"end")
    label(48,678,"Reversal and same-order groups require all four reference margins to reach 100 mm. All includes smaller margins.",16,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
