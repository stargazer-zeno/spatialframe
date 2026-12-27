"""Draw the MQ81 coverage and two-answer check from the public results.

python3 -BI scripts/mq81_chart.py RESULTS_JSON NEW_SVG
"""
import argparse
import json
from pathlib import Path


def draw(path, out):
    data = json.loads(path.read_bytes())
    main = data["main"]["combined"]
    stats = main["all"]["low"]
    n = main["all"]["pairs"]
    navy, teal, orange, grey = "#112f42", "#04736c", "#a4491b", "#506575"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="620" viewBox="0 0 980 620">',
             '<title>ASPset-510 train: height is a misleading shortcut for camera depth</title>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def rect(x,y,w,h,color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def text(x,y,s,size=16,color=navy,bold=False,align="start"):
        weight = 700 if bold else 400
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{color}" text-anchor="{align}">{s}</text>')

    rect(0,0,980,620,"#f8faf9")
    text(35,38,"ASPSET-510   /   TRAINING ANNOTATIONS                                      MQ81",14,teal,True)
    text(35,80,"Two wrong answers can look consistent",34,navy,True)
    text(35,115,f'Pick the lower ankle in both views. Of {n:,} frame pairs, '
         f'{stats["transition"]/n:.2%} match the expected change.',18)
    x = 35
    for name,code,color in [("Both correct","both",teal),("Both wrong","both_wrong",orange),
                            ("One correct","single",grey)]:
        w = 910*stats[code]/n
        rect(x,139,w-2,74,color)
        text(x+16,166,name,16,"white")
        text(x+16,197,f'{stats[code]:,}   {stats[code]/n:.2%}',19,"white",True)
        x += w
    text(35,246,"The first two segments both preserve the change pattern. Only the first gets both views right.",16)
    text(35,311,"Which order changes between cameras?",23,navy,True)
    for x,s in [(35,"ORDER THAT FLIPS"),(466,"FRAME PAIRS"),(605,"CLIPS"),(755,"PEOPLE"),(935,"1 Hz PAIRS")]:
        text(x,351,s,14,grey,True,"start" if x==35 else "end")
    for i,(k,name) in enumerate(zip("ABCD",["Depth only","Height only","Both","Neither"])):
        s = main["strata"][k]
        count = data["seconds"]["combined"]["strata"][k]["pairs"]
        y = 384+44*i
        color = orange if i==1 else navy
        rect(24,y-24,930,39,["#dff2ec","#fde9dd","white","white"][i])
        text(35,y,k+"   "+name,17,color,i<2)
        for x,a in zip((466,605,755,935),(s["pairs"],s["clips"],s["people"],count)):
            text(x,y,f"{a:,}",17,color,i<2,"end")
    text(35,566,"Each person and clip may appear in multiple rows. One time index can supply three camera pairs.",15,grey)
    text(35,592,"All counts use projected ankle annotations. No model predictions or image visibility labels are used.",15,grey)
    parts.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(parts)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    cli.add_argument("out",type=Path)
    draw(**vars(cli.parse_args()))
