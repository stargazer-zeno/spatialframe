"""Plot main and half-radius diagnostics by assignment without showing images.

python3 -BI scripts/mq190_plot.py RESULTS_JSON WINDOWS_JSON NEW_SVG
All quantities count times at which both camera predictions were correct.
"""
import json
import sys
from pathlib import Path


def draw(stat,w):
    if stat["views"]!=136 or not w["posthoc"]:
        raise ValueError("diagnostic scope")
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Do the two cameras agree on the person?</title>',
           '<desc>Paired accuracy under three automatic person policies. '
           'The 11-pixel window is a diagnostic control, not the primary comparison.</desc>',
           '<rect width="1100" height="708" fill="#f8f8f4"/>']
    ink,muted,teal,red,blue = "#132f43","#455e6d","#006d63","#af452d","#3568a2"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,width,height,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>')

    label(44,44,"SPATIALFRAME    /    MQ190       •       ASPSET-510 TRAINING VIDEO",16,teal,700)
    label(44,96,"Does depth help when both cameras find the person?",33,ink,700)
    label(44,134,"Two subjects    /    11 clips    /    68 paired times    /    13 strong reversals from one subject",18,muted)
    bar(44,161,1012,1,"#c6d1d1")
    label(44,202,"Target alignment",23,ink,700)
    label(44,234,"Both views pass two location checks",16,muted)
    label(535,202,"Both camera orders correct",23,ink,700)
    label(535,234,"Within the aligned times for each policy",16,muted)
    for i,(k,name) in enumerate((("largest","Largest box"),("first","Top score"),("central","Central box"))):
        y = 285+108*i
        v = w["strata"]["aligned"][k]
        n = v["times"]
        active = stat["strata"]["all"][k]["aligned"]
        if active[:3]!=[n,v["C"],v["D"][0]]:
            raise ValueError("window counts")
        label(44,y+20,name,18,ink,700)
        bar(182,y+3,215,20,"#e2e6e6")
        bar(182,y+3,215*n/68,20,teal)
        label(412,y+20,f"{n} / 68",18,teal,700)
        for j,(cnt,c) in enumerate(zip([v["C"],*v["D"]],(ink,red,blue))):
            base = y-16+24*j
            bar(535,base,376,16,"#e6ebeb")
            bar(535,base,376*cnt/max(n,1),16,c)
            label(928,base+14,f"{cnt} / {n}",16,c,700)
    for x,c,name in [(44,ink,"Pose only"),(283,red,"Pose + depth, 22 px (primary)"),
                     (685,blue,"Pose + depth, 11 px (control)")]:
        bar(x,593,17,17,c)
        label(x+27,608,name,17,ink)
    bar(44,632,1012,1,"#c6d1d1")
    label(44,671,"Aligned groups differ. The full-frame route had no complete pose in any of the 136 views.",18,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[3]).open("x") as f:
        print(draw(*(json.loads(Path(s).read_bytes()) for s in sys.argv[1:3])),file=f)
