"""Draw the prespecified MQ181 contrasts from aggregate results only.

python3 -BI scripts/mq181_plot.py RESULTS_JSON NEW_SVG
The first fallback column is displayed. The 18 boxed items stay separate.
"""
import json
from pathlib import Path
import sys


def draw(r):
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Transfer to real training questions</title>',
           '<desc>Identical supervised and consistent answers. Body order helps for steps and hurts on boards.</desc>',
           '<rect width="1100" height="708" fill="#f6f6f0"/>']
    ink,muted,blue,red = "#102d3b","#425864","#006c6a","#b34028"

    def label(x,y,s,size=18,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,color):
        if w:
            fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    a,b = [r[k]["sections"] for k in ("173_rgb","174_transfer")]
    label(51,51,"SPATIALFRAME     /     MQ181       •       TRAINING REPLAY",16,blue,700)
    label(51,102,"Cross-view training leaves every answer unchanged",33,ink,700)
    label(51,141,"Correct answers by method   •   Same fallback for each new comparison",19,muted)
    for x,s in zip([50,565],[a,b]):
        v = s["eligible"]
        bar(x,163,485,169,"#ffffff")
        label(x+23,199,"Full image" if s is a else "Selected person",21,ink,700)
        label(x+460,199,str(v["n"])+" questions",16,muted,400,"end")
        for i,key in enumerate(("Q","B")):
            y = 230+51*i
            value = v["methods"][key]["correct"][0]
            label(x+23,y+15,("Supervised","Consistent")[i],17,ink)
            bar(x+159,y,235,17,"#e1e7e6")
            bar(x+159,y,round(235*value/v["n"]),17,[muted,blue][i])
            label(x+459,y+16,str(value),21,ink,700,"end")
    label(51,382,"Replacing Full with body order",24,ink,700)
    label(51,413,"Full-image questions only   •   Both readouts produce the same changes",18,muted)
    label(520,457,"Lost",17,red,700,"end")
    label(579,457,"Recovered",17,blue,700)
    label(996,457,"Net",17,ink,700,"end")
    bar(549,471,2,141,"#a3b1b3")
    for i,(k,name) in enumerate((("person","Torso"),("step","Step"),("board","Board"))):
        v = a["category_"+k]
        delta = v["methods"]["B"]["vs_full"]
        g,h = delta["gain"][0],delta["loss"][0]
        y = 483+50*i
        label(51,y+17,name+"   ("+str(v["n"])+")",20)
        bar(550-48*h,y,48*h,22,red)
        bar(550,y,48*g,22,blue)
        label(536-48*h,y+17,h,18,red,700,"end")
        label(564+48*g,y+17,g,18,blue,700)
        label(996,y+17,f"{g-h:+d}",21,ink,700,"end")
    bar(51,635,996,1,"#a3b1b3")
    label(51,674,"MirrorQA training records   /   Qwen3.5-4B fallback   /   No independent test claims",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as out:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=out)
