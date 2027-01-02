"""Draw the fixed MQ210 comparisons. Use RESULTS.json DIAGNOSTIC.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data,extra):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ210 transfer to historical photos</title>',
           '<desc>Body-order accuracy after switching regressors, followed by an error breakdown of the two reference frames.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"MIRRORQA    /    TRAINING PHOTOS     •     MQ210",16,sea,True)
    text(42,80,"Where did the gains from video go?",33,ink,True)
    text(42,111,"Frozen models, identical poses and one vote per question. The two photo samples share historical groups.",17,muted)
    bar(30,138,1040,263,"white",12)
    text(52,172,"Body ordering by method",19,ink,True)
    for x,heading in zip([493,654,813,978],["Old fit","Scalar only","Direct","From joints"]):
        text(x,172,heading,17,muted,True,"middle")
    for i,(tag,section,label) in enumerate([("173_rgb","eligible","Full image"),
            ("174_transfer","eligible","Person box"),("174_transfer","unlinked","Box, no link to first sample")]):
        y = 213+i*47
        v = data["panels"][tag]["sections"][section]
        text(52,y,label,18,ink,True)
        old = v["methods"]["B"]["correct"][0]
        for j,(x,k) in enumerate(zip([493,654,813,978],["B","SB","DB","GB"])):
            win = v["methods"][k]["correct"][0]
            col = sea if win>old else orange if win<old else ink
            text(x,y,f'{win} / {v["n"]}',19,col,True,"middle")
    text(52,349,"Direct vs old fit",16,ink,True)
    r = data["panels"]["173_rgb"]["paired"]["eligible"]["DB-B"]
    lo,hi = r["interval_pp"]
    text(224,349,f'Full image    {r["pp"]:+.2f} pp      •      95% group bootstrap interval   [{lo:.2f}, {hi:.2f}]',16,ink)
    assert extra["common_changed_groups"]==1
    text(52,380,"The only full-image correction and the only box regression belong to the same historical group.",16,muted)
    bar(30,423,1040,212,"white",12)
    text(52,461,"Direct model on the 67 full-image questions",20,ink,True)
    text(52,491,"The two outputs answer different physical questions. Here we compare both with the recorded answer.",16,muted)
    diag = extra["173_rgb"]["choices"]["D"]
    x = 52
    pairs = [("both_right","Both correct",sea),("body_only","Body only","#315f99"),
             ("camera_only","Camera only","#865790"),("both_wrong","Both wrong",orange)]
    for key,_,col in pairs:
        w = 990*diag[key]/67
        bar(x,516,w-2,31,col,2)
        x += w
    for i,(key,label,col) in enumerate(pairs):
        x = 52+247*i
        bar(x,578,14,14,col,2)
        text(x+24,591,label,16,ink)
        text(x+193,592,diag[key],20,col,True,"end")
    text(40,674,"All photos were previously used for development. These counts do not measure the ability to infer the intended frame.",15,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,extra,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text()),json.loads(extra.read_text())))
