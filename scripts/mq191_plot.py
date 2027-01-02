"""Compare paired hits under a common leg-availability mask.

python3 -BI scripts/mq191_plot.py RESULTS_JSON NEW_SVG
"""
import json
import sys
from pathlib import Path


def draw(data):
    if data["guide"]["shared"]!=[1,5]:
        raise ValueError("expected fixed support")
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>What changes when only the measured directions change?</title>',
           '<desc>Keeping available leg readings fixed, half-window signs help overall. '
           'They lose or tie on the thirteen strong camera-order reversals.</desc>',
           '<rect width="1100" height="708" fill="#f8f8f4"/>']
    ink,muted,teal,red,blue = "#132f43","#455e6d","#006d63","#af452d","#3568a2"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,width,height,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>')


    label(44,44,"SPATIALFRAME    /    MQ191      •      ASPSET-510 TRAINING VIDEO",16,teal,700)
    label(44,96,"Changing the direction alone helps overall",35,ink,700)
    label(44,135,"The gain disappears when the correct order reverses between cameras.",22,muted)
    label(44,191,"PERSON SOURCE",15,muted,700)
    routes = ["reference","largest","first","central"]
    for j,title in enumerate(("Reference joints","Largest box","First detection","Central box")):
        label(44,266+76*j,title,19,ink,700 if j==1 else 400)
    for x,key,n,title in [(251,"all",68,"All paired times"),(674,"reverse",13,"Strong reversals")]:
        label(x,191,f"{title}    /    n = {n}",19,ink,700)
        for i,route in enumerate(routes):
            v = data["routes"][route]["groups"][key]
            if v["n"]!=n:
                raise ValueError("paired count")
            u,w = v["D"][1],v["D"][5]
            color = teal if w>u else red if w<u else muted
            y = 259+76*i
            for j,(val,c) in enumerate(((u,blue),(w,ink))):
                bar(x,y-18+20*j,211,13,"#dfe6e5")
                bar(x,y-18+20*j,val/n*211,13,c)
            label(x+231,y+6,f"{u} → {w}",19,ink)
            label(x+360,y+6,f"{w-u:+d}" if w!=u else "0",21,color,700,"end")
    for x,name,c in [(44,"22 px signs",blue),(236,"11 px signs",ink)]:
        bar(x,541,16,16,c)
        label(x+28,555,name,18,ink)
    label(449,555,"Same valid leg readings in both comparisons",18,muted)
    bar(44,584,1012,1,"#c6d1d1")
    label(44,624,"Both camera orders must be correct. Missing decisions count as failures.",19,ink)
    label(44,663,"Two people, 11 clips. One person supplies all 13 reversals. Window size is a diagnostic control.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
