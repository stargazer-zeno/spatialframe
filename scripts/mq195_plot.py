"""Plot the prediction changes and competing frame decisions from aggregates.

python -BI scripts/mq195_plot.py RECOUNT RESULTS DIAGNOSTIC NEW_SVG
Reads no per-question votes. The first fallback column is the primary one.
"""
import json
import sys
from pathlib import Path


def draw(recount,results,extra):
    if results["primary"]!=["173_rgb","eligible","G-C",0] or results["order"]!=recount["order"]:
        raise ValueError("primary")
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>Do updated distances change the answers?</title>',
           '<desc>Identical pooled answers for both sets. Camera and body predictions sometimes disagree.</desc>',
           '<rect width="1100" height="708" fill="#f8f8f4"/>']
    ink,muted,teal,red = "#183346","#465f6b","#036b67","#ae4724"
    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,width,height,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>')


    label(40,43,"SPATIALFRAME   /   MQ195       •       MIRRORQA TRAINING PHOTOS",16,teal,700)
    label(40,94,"Different distance estimates, identical answers",34,ink,700)
    label(40,132,"Mean of 13 frozen predictions per question. The two panels are evaluated separately.",18,muted)
    for j,(key,name) in enumerate((("173_rgb","Full image"),("174_transfer","Person crop"))):
        x = 40+j*528
        info = recount["panels"][key]
        sec = results["panels"][key]["sections"]["eligible"]
        row = extra["panels"][key]["cases"]["eligible"]
        n = sec["n"]
        count = info["eligible"]["bounds"]["G-C"]["changed"][0]
        if count or row["n"]!=n or sec["methods"]["G"]["correct"]!=sec["methods"]["C"]["correct"]:
            raise ValueError("figure assumption")
        bar(x,162,488,180,"#e7eeeb")
        label(x+18,198,f"{name}   /   {n} questions",21,ink,700)
        label(x+18,247,f"{count} changed",31,teal,700)
        label(x+18,283,f'Both distance methods score {sec["methods"]["G"]["correct"][0]}/{n}',18,ink,700)
        label(x+18,317,f'Median absolute shift   {info["folds"]["median_mm"]:.1f} mm',17,muted)
        label(x,398,"Camera order vs body direction",20,ink,700)
        label(x,430,f'{row["disagree"]} disagreements in {row["groups"]} groups',17,muted)
        a,b,c,d = [row[k] for k in ("both_right","camera_only","body_only","both_wrong")]
        if a+b+c+d!=n:
            raise ValueError("panel coverage")
        pos = x
        for i,(v,labeltext,color) in enumerate(zip((a,b,c,d),("Both correct","Camera only","Body only","Both wrong"),
                                      (ink,red,teal,"#748590"),strict=True)):
            w = v*488/n
            bar(pos,456,w,28,color)
            pos += w
            xx,yy = x+(i%2)*252,524+(i//2)*39
            bar(xx,yy-14,13,13,color)
            label(xx+23,yy,labeltext,17,muted)
            label(xx+197,yy,str(v),19,color,700,"end")
    bar(40,594,1016,1,"#b2c3c2")
    label(40,637,"The counts compare predicted answers with historical training records.",19,ink,700)
    label(40,673,"Distance shifts use model units. The photos have no reference depth or frame labels.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[4]).open("x") as f:
        print(draw(*(json.loads(Path(k).read_bytes()) for k in sys.argv[1:4])),file=f)
