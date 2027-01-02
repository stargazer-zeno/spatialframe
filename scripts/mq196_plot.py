"""Draw the measured routing and skeleton contrasts without individual examples.

python -BI scripts/mq196_plot.py RECOUNT RESULTS SKELETON NEW_SVG
Inputs are the three aggregate JSON reports, output is a standalone SVG.
"""
import json
from pathlib import Path
import sys
from html import escape


def render(recount,results,skeleton):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
        '<title>Question routing and signed distance errors</title>',
        '<rect width="1100" height="708" fill="#f5f6f5"/>']
    ink,body,cam,red = "#172d46","#147972","#4766a0","#b34737"
    def label(x,y,s,size=17,c=ink,bold=False):
        weight = 700 if bold else 400
        parts.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans" font-weight="{weight}" '
                     f'font-size="{size}" fill="{c}">{escape(str(s))}</text>')
    def bar(x,y,w,h,c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{c}"/>')
    label(40,47,"When the question alone chooses the frame",30,ink,True)
    label(41,81,"MirrorQA   /   Reused training photos   /   Correct answers with Qwen3.5-4B fallback",18)
    for x,key,title in [(41,"173_rgb","Full image"),(561,"174_transfer","Person box")]:
        r = results["panels"][key]["sections"]["eligible"]
        n = r["n"]
        s = recount["panels"][key]["eligible"]
        label(x,126,f'{title}   ·   {n} questions',20,ink,True)
        for j,(k,name,c) in enumerate([("B","Body",body),("Q","Question (2)",body),
                                    ("C","Camera",cam),("Rule","Action rule",ink),
                                    ("Four","Question (4)",red),("Full","Full fallback",red)]):
            t = r["methods"][k]["correct"][0]
            y = 145+33*j
            label(x,y+15,name)
            bar(x+138,y,265,17,"#dde3e8")
            bar(x+138,y,265*t/n,17,c)
            label(x+417,y+15,f"{t}/{n}",17,c,True)
        label(x,370,f'Camera choices (2)   {s["selected_c"]}     Order conflicts (4)   {s["fallback"]["conflict"]}',16)
    bar(40,393,1010,1,"#b0bdc6")
    label(40,433,"Which measurement fails when both true offsets are large?",24,ink,True)
    label(41,465,"ASPset-510   /   Held-person projections   /   Both offsets at least 100 mm in magnitude",17)
    colors = (body,red,cam,ink)
    for j,txt in enumerate(("Both correct","Only camera wrong","Only body wrong","Both wrong")):
        x = 42+255*j
        bar(x,492,17,17,colors[j])
        label(x+26,507,txt,17)
    for j,k in enumerate(("same","opposite")):
        g = skeleton["rows"]["strong"][k]
        y = 534+59*j
        label(42,y+20,("Same sign","Opposite signs")[j],17,ink,True)
        label(42,y+39,f'{g["n"]:,} views',14)
        x = 228
        for c,field in zip(colors,("both","camera_wrong_only","body_wrong_only","neither")):
            f = g[field]/g["n"]
            bar(x,y,820*f,38,c)
            if 820*f>62:
                label(x+10,y+25,f"{100*f:.1f}%",17,"white",True)
            x += 820*f
    label(41,679,"The lower panel measures geometry with known axes. Views from one person are correlated.",16)
    return "\n".join(parts+["</svg>"])+"\n"


if __name__=="__main__":
    with Path(sys.argv[4]).open("x") as f:
        f.write(render(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:4])))
