"""Draw the fixed MQ199 effects. Use RESULTS.json JOINTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data,detail):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ199 diagnostic interventions on ASPset-510 training video</title>',
           '<desc>Paired changes after replacing conflicting boxes and projecting joint groups.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    table = data["selection"]["summary"]["all"]
    text(42,41,"ASPset-510    /    TRAINING DIAGNOSTIC     •     MQ199",16,sea,True)
    text(42,83,"Changing the selected box affects each judgment differently",30,ink,True)
    text(42,118,"Each success requires both cameras to be correct. Both interventions use reference information.",18)
    bar(32,148,1036,214,"white",13)
    text(58,185,"1    Replace conflicting person boxes",21,ink,True)
    text(1034,185,"All 65 pairs",17,muted,False,"end")
    text(58,223,"Target",16,muted)
    text(313,223,"Correct pairs",16,muted)
    text(564,223,"Loss",16,orange,True,"end")
    text(663,223,"Gain",16,sea,True)
    text(989,223,"Net",16,muted,True,"end")
    for i,(key,title) in enumerate((("C","Camera depth"),("B","Body front / back"))):
        v = table[key]
        y = 269+53*i
        text(58,y,title,19,ink,True)
        text(313,y,f'{v["original"]["both"]} → {v["replaced"]["both"]}',20)
        loss,gain = v["loss"],v["gain"]
        bar(614-loss*27,y-17,loss*27,20,orange)
        bar(614,y-17,gain*27,20,sea)
        bar(613,y-22,2,30,ink)
        text(605-loss*27,y,f'−{loss}',16,orange,True,"end")
        text(626+gain*27,y,f'+{gain}',16,sea,True)
        text(989,y,f'{gain-loss:+d}',23,ink,True,"end")
    bar(32,383,1036,237,"white",13)
    text(58,421,"2    Replace joint groups at matching locations",21,ink,True)
    text(1034,421,"42 aligned pairs",17,muted,False,"end")
    text(58,458,"Net contribution in pairs, averaged over all six replacement orders",17,muted)
    for j,title in enumerate(("Shoulders & hips","Knees","Ankles","All groups")):
        text(398+177*j,498,title,16,ink,True,"middle")
    for i,(key,title) in enumerate((("C","Camera depth"),("B","Body front / back"))):
        y = 541+44*i
        text(58,y,title,18)
        values = [detail["both"][key]["shapley"][k]["net"] for k in "TKA"]
        for j,val in enumerate(values+[sum(values)]):
            x = 398+177*j
            bar(x-75,y-26,150,35,"#d8eee7" if val>0 else "#fbe6db",4)
            text(x,y,f"{val:+.2f}",18,sea if val>0 else orange,True,"middle")
    text(42,657,"The two panels use different denominators. Their gains cannot be added.",18,ink,True)
    text(42,687,"Projected joints diagnose errors. A deployable selector would have to work without them.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,details,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text()),json.loads(details.read_text())))
