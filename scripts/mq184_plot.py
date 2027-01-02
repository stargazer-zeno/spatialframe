"""Generate a two-panel MQ184 graphic from the aggregate summary.

python3 -BI scripts/mq184_plot.py RESULTS_JSON NEW_SVG
No per-frame information, packages or image files required.
"""
import json
import sys
from pathlib import Path


def draw(stat):
    sc = stat["scenarios"]
    a = sc["stress"]["LR_reverse"]
    names = stat["methods"]
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Joint accuracy with noisy local depth signs</title>',
           '<desc>Reverse-order views and two comparison groups. The intervals resample people.</desc>',
           '<rect width="1100" height="708" fill="#f7f7f2"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#b74328"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,w,h,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(48,48,"SPATIALFRAME    /    MQ184       •       ASPSET-510 TRAINING SKELETONS",16,teal,700)
    label(48,98,"Clean training wins on the reversal subset",36,ink,700)
    label(48,135,"Both orders correct in both views   /   Equal weight per person   /   75% retention per sign",18,muted)
    bar(44,160,1012,307,"white")
    label(67,194,"Opposite camera orders",21,ink,700)
    label(1027,194,f'{a["n"]:,} view pairs    •    13 people',16,muted,400,"end")
    for key,title,color,x in (("B","2D only",muted,68),("D","Clean training",teal,239),("R","Noise training",red,456)):
        bar(x,217,22,4,color)
        label(x+29,224,title,16)
    xx = [111,222,333,444,666]
    cases = ("p0","p10","stress","p30","p50")
    def height(val):
        return 397 - (val-25)*3.6
    for v in (30,40,50,60):
        y=height(v)
        bar(107,y,565,1,"#d9e3e2")
        label(97,y+5,f"{v}%",14,muted,400,"end")
    bar(xx[2]-1,241,2,161,"#baaaaa")
    for key,c in (("B",muted),("D",teal),("R",red)):
        pts = [(x,height(sc[case]["LR_reverse"]["macro_pct"][names.index(key)])) for x,case in zip(xx,cases)]
        pairs = " ".join(f"{x},{y}" for x,y in pts)
        fig.append(f'<polyline points="{pairs}" fill="none" stroke="{c}" stroke-width="3"/>')
        for x,y in pts:
            fig.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{c}"/>')
    for x,v in zip(xx,("0","10","20","30","50")):
        label(x,421,v+"%",15,ink,700 if v=="20" else 400,"middle")
    label(388,450,"Flip probability given retention",15,muted,400,"middle")
    d = a["comparisons"]["D"]
    lo,hi = d["interval_pp"]
    label(731,257,"At 20% flips",20,ink,700)
    label(731,304,f'{sum(d["delta_pp"])/a["people"]:+.2f} pp',36,red,700)
    label(731,334,"Noise minus clean training",17)
    label(731,372,"95% subject bootstrap",16,muted)
    label(731,399,f'{lo:+.2f} to {hi:+.2f} points',18,ink,700)
    label(48,506,"What changes across groups at 20% flips?",22,ink,700)
    for x,t in zip((52,429,619,820,1030),("Left and right cameras","2D only","Clean","Noise","Noise − clean")):
        label(x,544,t,16,muted,600,"start" if x==52 else "end")
    for j,(group,title) in enumerate((("LR_reverse","Opposite order"),("LR_same","Same order"),("all","All time points"))):
        y=574+31*j
        label(52,y,title)
        b,c,r=[sc["stress"][group]["macro_pct"][names.index(k)] for k in ("B","D","R")]
        for x,v in zip((429,619,820),(b,c,r)):
            label(x,y,f"{v:.2f}%",17,ink,400,"end")
        label(1030,y,f"{r-c:+.2f} pp",17,red if r<c else teal,700,"end")
    label(48,681,"Signs are simulated from reference skeletons. Real image depth errors remain unknown.",17,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
