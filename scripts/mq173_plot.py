"""Plot aggregate MQ173 tool outcomes and paired changes, using only stdlib.

python3 -BI scripts/mq173_plot.py RESULTS_JSON NEW_SVG
The chart distinguishes missing evidence from mistakes and from model fallback.
"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape
from xml.etree.ElementTree import fromstring


def chart(data):
    sec=data["sections"]["all"]
    rows=sec["methods"]
    n=sec["n"]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 678" width="1020" height="678" role="img" aria-labelledby="title desc">',
           '<title id="title">Camera and body order on 67 training requests</title>',
           '<desc id="desc">Counts of correct, incorrect and missing tool outputs before fallback. Final counts for each model and paired comparisons on shared evidence are separate.</desc>',
           '<rect width="1020" height="678" fill="#f7f9fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']
    def text(x,y,label,sz=15,bold=False,align="start",color="#17324a"):
        weight=700 if bold else 400
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-size="{sz}" font-weight="{weight}">{escape(str(label))}</text>')
    def rect(x,y,w,h,fill):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
    text(32,43,"Does body orientation improve the answer?",26,True)
    text(32,71,"MirrorQA training archive  /  67 requests  /  Same people, same candidate locations",16)
    colors=["#096d6a","#aa4a27","#dae2eb"]
    for x,label,col in zip([33,194,370],["Tool correct","Tool incorrect","Use markers"],colors):
        rect(x,99,15,15,col)
        text(x+24,112,label)
    text(874,110,"Final correct / 67",16,True,"middle")
    for j,v in enumerate(("Q4","Q8","IV")):
        text(804+70*j,139,v,14,True,"middle")
    methods=("old","old2d","camera","image","facing","body")
    labels=("Old camera","Old + 2D facing","New camera","New + 2D facing","New + 3D facing","New 3D order")
    for i,(name,label) in enumerate(zip(methods,labels)):
        row=rows[name]
        y=154+43*i
        text(32,y+20,label,15,True)
        values=[row["correct_tool"],row["wrong_tool"],n-row["covered"]]
        x=198
        for j,(v,col) in enumerate(zip(values,colors)):
            rect(x,y,v*8,28,col)
            if v:
                text(x+4*v,y+20 if v>1 else y-2,v,14 if v>1 else 11,True,"middle",
                     "#17324a" if j==2 or v==1 else "white")
            x+=v*8
        for j,v in enumerate(row["correct"]):
            text(804+70*j,y+20,v,16,True,"middle")
    rect(32,420,950,1,"#bccbd7")
    text(32,456,"Where both methods give a tool answer",19,True)
    text(32,484,"New 3D order versus new 2D facing correction. Each question counts once across models.",15)
    for x,t in zip((32,372,531,711,899),("Request","Both vote","Switched","Fixed","Lost")):
        text(x,517,t,14,True,"start" if x==32 else "middle")
    for i,(key,label) in enumerate((("all","All"),("person","Body cue"),("board","Board cue"),("step","Step cue"))):
        t=data["sections"][key]["contrasts"]["body_vs_image"]
        y=544+25*i
        text(32,y,label,15)
        for x,k in zip((372,531,711,899),("common","opposite","joint_gain","joint_loss")):
            text(x,y,t[k],15,True,"middle")
    text(32,653,"Old = Depth Anything V2 Small. New = Depth Pro. All scores use development data.",14)
    parts.append("</g></svg>")
    result="\n".join(parts)+"\n"
    fromstring(result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.out.open("x") as stream:
        stream.write(chart(json.loads(a.source.read_text())))
