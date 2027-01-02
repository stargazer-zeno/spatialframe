"""Plot paired performance and the location of changed predictions from aggregates.

python3 -BI scripts/mq189_plot.py RESULTS_JSON CHECK_JSON NEW_SVG
No images or identifiers enter the published graphic.
"""
import json
import sys
from pathlib import Path


def draw(stat,audit):
    if stat["images"]!=16 or stat["times"]!=8:
        raise ValueError("fixed batch")
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Who is in the selected box?</title>',
           '<desc>Two-camera performance and reference hip coverage. One training subject.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(44,47,"SPATIALFRAME    /    MQ189       •       ASPSET-510 TRAINING VIDEO",16,teal,700)
    label(44,99,"Which person supplied the depth cues?",36,ink,700)
    label(44,139,"One person of interest    /    Two clips    /    Eight paired time points    /    No strong reversals",18,muted)
    bar(44,166,1012,1,"#c6d1d1")
    label(44,212,"Largest box covers reference hip midpoint",21,ink,700)
    for i,(name,k) in enumerate((("Left camera","left"),("Right camera","right"))):
        a = stat["people"][k]
        n = a["images"]-a["outside"]-a["unselected"]
        y = 241+45*i
        label(44,y+18,name,18)
        for j in range(a["images"]):
            bar(191+j*33,y,28,22,teal if j<n else "#e6c0b3")
        label(481,y+18,f"{n} / 8",18,ink,700,"middle")
    label(593,212,"C to D changes in the automatic route",21,ink,700)
    for i,(name,k) in enumerate((("Hip inside","inside"),("Hip outside","outside"))):
        r = audit["largest_main_change"][k]
        y = 259+45*i
        label(593,y,name,18)
        label(734,y,f'{r["views"]} views',18,muted)
        label(862,y,f'{r["gain"]} gains,  {r["loss"]} losses',18,red if r["gain"] else ink,700)
    bar(44,347,1012,1,"#c6d1d1")
    label(44,390,"Both cameras correct",22,ink,700)
    label(44,423,"Pose features   /   Depth sampling",17,muted)
    label(420,423,"C    Pose only",17,ink,700)
    label(747,423,"D    Pose + depth",17,teal,700)
    for i,(k,name) in enumerate((("GG","Reference   /   Reference"),("PG","Largest box   /   Reference"),
                                 ("GP","Reference   /   Largest box"),("PP","Largest box   /   Largest box"))):
        y = 445+i*43
        label(44,y+17,name,18,ink,700 if i==3 else 400)
        for x,m,c in ((420,0,ink),(747,2,teal)):
            n = stat["crossed"]["largest"]["main"]["counts"][k]["both"][m]
            bar(x,y,208,19,"#dfe6e5")
            bar(x,y,26*n,19,c)
            label(x+227,y+16,f"{n} / 8",17,c,700)
    bar(44,628,1012,1,"#c6d1d1")
    label(44,671,"Coverage is a location check. A matching answer alone cannot verify who was measured.",18,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[3]).open("x") as f:
        print(draw(*(json.loads(Path(s).read_bytes()) for s in sys.argv[1:3])),file=f)
