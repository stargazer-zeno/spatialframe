"""Draw the MQ82 transfer comparison and cancellation counts from aggregate JSON.

python3 -BI scripts/mq82_chart.py RESULTS_JSON NEW_SVG
"""
import argparse
import json
from pathlib import Path


def run(results,out):
    data = json.loads(results.read_text())["models"]
    navy,teal,orange,grey = "#112f42","#086c63","#b04c18","#4e6672"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="622" viewBox="0 0 980 622">',
             '<title>MQ82 held-object paths on exposed HICO training panels</title>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def rect(x,y,w,h,c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def text(x,y,s,size=16,c=navy,b=False,align="start"):
        weight = 700 if b else 400
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{c}" text-anchor="{align}">{s}</text>')

    rect(0,0,980,622,"#f8faf9")
    text(32,36,"HICO   /   EXPOSED TRAINING PANELS                                      MQ82",14,teal,True)
    text(32,80,"Can a joint head fix errors that cancel?",33,navy,True)
    text(32,126,"1   Supplied wrists, common 84 photos",21,navy,True)
    text(32,158,"Correct final answers split by whether the two intermediate labels agree with the references.",16)
    rect(32,181,16,16,teal)
    rect(321,181,16,16,orange)
    text(57,195,"Both correct",15,teal,True)
    text(347,195,"Both wrong",15,orange,True)
    for j,name in enumerate(("q4","q8")):
        a = data[name]["supplied"]["common"]
        for i,k in enumerate(("original","switch")):
            row = a[k]
            y = 213+j*81+i*36
            x = 223
            text(32,y+21,("4B" if not j else "8B")+("   Original" if not i else "   Switch path"))
            for tag,color in (("both",teal),("cancel",orange)):
                w = row[tag]*12.0
                rect(x,y,w,28,color)
                text(x+w/2,y+20,row[tag],15,"white",True,"middle")
                x += w
            text(x+14,y+21,f'= {row["hits"]}',16,navy,True)
    text(32,409,"2   Automatic wrists, transfer to new object names",21,navy,True)
    text(32,441,"Every method uses 354 visual requests plus pose estimation. Intermediate labels are proxies.",16)
    for x,heading in ((335,"FINAL / 242"),(570,"BOTH CORRECT / 114"),(855,"BOTH WRONG / 114")):
        text(x,482,heading,14,grey,True,"middle")
    for j,k in enumerate(("A","I","R")):
        y = 519+35*j
        if k=="R":
            rect(21,y-24,935,33,"#dcefe9")
        text(32,y,{"A":"A   Two colors","I":"I    Two heads","R":"R   Robust joint"}[k],16,navy,True)
        a,b = (data[z]["policies"][k] for z in ("q4","q8"))
        for x,(u,v) in zip((335,570,855),[(a["all"][0],b["all"][0]),
                            *[(a["matched"][t],b["matched"][t]) for t in ("both","cancel")]]):
            text(x,y,f"4B   {u}      8B   {v}",16,navy,False,"middle")
    parts.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(parts)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results",type=Path)
    cli.add_argument("out",type=Path)
    run(**vars(cli.parse_args()))
