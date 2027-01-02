"""Draw the fixed MQ205 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ205 body and camera predictions</title>',
           '<desc>Automatic pose selection. Compare matched, swapped and repeated outputs. Count a moment only if all four answers are correct.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    sets = data["center"]["sets"]
    main = sets["all"]
    n = main["n"]
    text(42,40,"ASPset-510    /    TRAINING VIDEO     •     MQ205",16,sea,True)
    text(42,82,"One person, two questions, two cameras",33,ink,True)
    text(42,116,f"{n} moments from 13 people. Choose the eligible person nearest the center in each view.",18,muted)
    bar(30,142,1040,248,"white",12)
    for x,label in ((52,"Outputs"),(267,"All four correct"),(697,"Body pair"),(859,"Camera pair")):
        text(x,178,label,17,ink,True)
    labels = ("Matched","Swapped","Body twice","Camera twice")
    for i,key in enumerate(("matched","swapped","body_only","camera_only")):
        item = main["methods"][key]
        v = item["all_four"]
        shade = sea if i==0 else orange if i==1 else muted
        y = 224+i*44
        text(52,y,labels[i],18,shade,True)
        bar(267,y-16,325,16,"#e5ebed",4)
        bar(267,y-16,v*325/n,16,shade,4)
        text(610,y,v,19,shade,True)
        for x,k in ((741,"body"),(916,"camera")):
            text(x,y,item[k]["correct"],18,ink,False,"middle")
    bar(30,404,1040,174,"white",12)
    text(52,439,"Views with opposing targets",17,ink,True)
    for x,label in ((408,"Moments"),(567,"Matched"),(726,"Swapped"),(929,"Net")):
        text(x,439,label,17,ink,True,"middle")
    for i,k in enumerate(("zero","one","two")):
        row = sets[k]
        v = row["methods"]
        y = 477+i*36
        text(52,y,("Neither view","One view","Both views")[i],17,muted)
        net = row["matched_minus"]["swapped"]["net"]
        for x,num,color in ((408,row["n"],ink),(567,v["matched"]["all_four"],sea),
                            (726,v["swapped"]["all_four"],orange),(929,f"{net:+d}",ink)):
            text(x,y,num,18,color,True,"middle")
    bar(30,594,1040,75,ink,12)
    delta = data["primary"]
    lo,hi = delta["uncertainty"]["interval_pp"]
    text(52,625,"Matched minus swapped",19,"white",True)
    text(52,651,"All four correct",16,"#dbe8ed")
    text(457,628,f'{delta["macro_pp"]:+.2f} pp    [{lo:+.2f}, {hi:+.2f}]',23,"white",True)
    text(457,652,"Mean and 95% bootstrap interval by participant",15,"#dbe8ed")
    b = sets["boundary"]["n"]
    text(38,697,f"A missing answer counts as a failure. Opposing-target groups omit {b} boundary moments. Question types are supplied.",14,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
