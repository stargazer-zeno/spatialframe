"""Draw the fixed MQ208 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ208 frozen camera models and reference frames</title>',
           '<desc>Camera order in both views. Compare unmodified and augmented training. Separately check assigned versus swapped outputs.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"ASPset-510    /    TRAINING VIDEO     •     MQ208",16,sea,True)
    text(42,80,"Testing frozen models on 78 separate clips",32,ink,True)
    text(42,113,"One moment per clip, two camera views, 13 people. All figures below use the eligible person nearest the center.",16,muted)
    bar(30,139,1040,236,"white",12)
    text(52,175,"1    Camera order correct in both images",22,ink,True)
    text(52,203,"Each view uses a model trained without its side. The pair counts only when both answers are right.",16,muted)
    q = data["center"]["other"]["sets"]["all"]
    for i,(m,label,col) in enumerate((("base","Original model",muted),("augment","Rotation augmentation",sea))):
        y = 245+i*46
        n = q["methods"][m]["both"]
        text(52,y,label,18,ink,i==1)
        bar(311,y-19,590,23,"#e3eaed",3)
        bar(311,y-19,590*n/q["n"],23,col,3)
        text(924,y,f'{n} / {q["n"]}',19,col,True)
    p = data["primary"]
    lo,hi = p["uncertainty"]["interval_pp"]
    text(52,346,f'Change    {p["macro_pp"]:+.2f} pp      •      95% interval by person    [{lo:+.2f}, {hi:+.2f}]',18,ink,True)
    bar(30,392,1040,241,"white",12)
    text(52,431,"2    Both questions correct in both images",22,ink,True)
    text(52,459,"The original three-camera models stay fixed. Only the assignment to body and camera questions changes.",16,muted)
    g = data["center"]["three"]["all"]
    for i,(m,label,col) in enumerate((("matched","Assigned as trained",sea),("swapped","Swapped outputs",orange))):
        y = 504+46*i
        text(52,y,label,18,ink,i==0)
        bar(311,y-19,590,23,"#e3eaed",3)
        bar(311,y-19,590*g[m]/q["n"],23,col,3)
        text(924,y,f'{g[m]} / {q["n"]}',19,col,True)
    d = data["center"]["paired"]
    text(52,602,f'Correct only when assigned    {d["gain"]}      •      Correct only when swapped    {d["loss"]}',18,ink,True)
    text(40,675,"The panels use different outcomes. The assignment comparison is diagnostic and assumes the question type is known.",15,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
