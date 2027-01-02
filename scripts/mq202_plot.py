"""Draw the fixed MQ202 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ202 single-view error detection on ASPset-510 training video</title>',
           '<desc>Single-axis risk and absolute body margin had similar error ranking. Position agreement mattered.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    a = data["inference"]["methods"]
    text(42,39,"ASPset-510    /    TRAINING VIDEO     •     MQ202",16,sea,True)
    text(42,82,"Which answers should we review first?",33,ink,True)
    text(42,117,"31 errors in 128 answered views. A higher AUROC means better error detection. No answers were changed.",17,muted)
    bar(30,145,1040,334,"white",12)
    for xx,title in [(52,"Signal"),(306,"Error AUROC and 95% interval"),(825,"Errors in first…")]:
        text(xx,180,title,17,ink,True)
    text(842,208,"12",15,muted)
    text(956,208,"25",15,muted)
    def pos(x):
        return 306+500*x
    for tick in (.3,.4,.5,.6,.7,.8,.9,1.):
        x = pos(tick)
        bar(x,216,2 if tick==.5 else 1,247,"#91a9b5" if tick==.5 else "#e6edef")
        text(x,206,f"{tick:.1f}",13,muted,False,"middle")
    keys = ["loss","margin","radius","confidence","mirror","tight"]
    names = ["Knee response loss","Body margin","Distance to reversal",
             "Knee confidence","Mirror shift","Crop shift"]
    for i,(key,title) in enumerate(zip(keys,names)):
        row = a[key]
        y = 238+42*i
        color = sea if i==0 else ink if i==1 else muted
        text(52,y,title,17,color,i<2)
        text(310,y,f'{row["auc"]:.3f}',17,color,True)
        low,high = row["ci"]
        bar(pos(low),y-9,pos(high)-pos(low),4,color,2)
        svg.append(f'<circle cx="{pos(row["auc"])}" cy="{y-7}" r="7" fill="{color}"/>')
        for col,rec in enumerate(data["review"][key]):
            text(852+114*col,y,f'{rec["errors"]:g}',18,color,True,"middle")
    bar(30,498,1040,155,"#142d45",12)
    text(54,534,"KNEE RESPONSE LOSS    /    POSITION AGREEMENT WITH THE REFERENCE",16,"#b6ded8",True)
    for i,k in enumerate(("aligned","conflict")):
        row = data["groups"][k]
        x = 54+520*i
        text(x,580,"Aligned" if i==0 else "Conflicting",23,"white",True)
        text(x,621,f'{row["errors"]} errors / {row["answered"]} views',18,"#edf4f7")
        text(x+242,581,f'{row["auc"]["loss"]:.3f}',32,"#9cf0da" if i==0 else "#ffbb94",True)
        text(x+242,621,"AUROC",17,"#edf4f7")
    text(42,688,"Intervals resample 13 people. Position groups are for diagnosis only. The two unanswered views are excluded.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
