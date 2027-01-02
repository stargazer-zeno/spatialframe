"""Draw the fixed MQ204 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ204 person selection on ASPset-510 training video</title>',
           '<desc>Joint successes require alignment and body direction at both cameras. Occlusion sensitivity ties random masking in total successes.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    rows = data["table"]
    text(42,39,"ASPset-510    /    TRAINING VIDEO     •     MQ204",16,sea,True)
    text(42,80,"Does sensitivity to masking identify the actor?",31,ink,True)
    text(42,114,"65 moments across 13 people. Each check must pass in both views. All methods use the same pose pool.",17,muted)
    bar(30,139,1040,358,"white",12)
    for x,title in ((54,"Selection rule"),(301,"Aligned and correct"),(724,"Aligned"),(895,"Body correct")):
        text(x,176,title,17,ink,True)
    keys = ("center","largest","motion","skeleton","random","near","far")
    labels = ("Nearest center","Largest box","Motion score","Far minus near","Random difference","Near masked","Far masked")
    for i,(k,title) in enumerate(zip(keys,labels,strict=True)):
        row = rows[k]
        y = 221+41*i
        count = row["heads"]["B"]["bound"]
        color = sea if i==0 else orange if i==3 else muted
        text(54,y,title,17,color,i in (0,3))
        bar(301,y-15,325,15,"#e5ebed",4)
        bar(301,y-15,count*5,15,color,4)
        text(643,y,count,19,color,True)
        text(760,y,row["location"]["both"],18,ink,False,"middle")
        text(953,y,row["heads"]["B"]["both"],18,ink,False,"middle")
    bar(30,514,1040,126,ink,12)
    text(55,545,"Joint changes relative to nearest center",18,"white",True)
    r = data["comparisons"]["skeleton"]["heads"]["B"]["bound_change"]
    for x,label,val in ((55,"gained",r["gain"]),(275,"lost",r["loss"])):
        text(x,600,val,32,"white",True)
        text(x+55,600,label,19,"white")
    lo,hi = data["main"]["uncertainty"]["interval_pp"]
    text(504,594,f'{data["main"]["macro_pp"]:+.1f} pp   [{lo:+.1f}, {hi:+.1f}]',27,"white",True)
    text(505,620,"Mean change and 95% interval by participant",15,"#dfeff1")
    text(42,684,"Alignment uses reference positions only for evaluation. Each mask covers 20% of the unpadded crop, rounded down.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
