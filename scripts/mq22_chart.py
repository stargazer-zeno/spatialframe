"""Draw the two coverage panels from MQ22 aggregate counts only.

Usage: python -B scripts/mq22_chart.py summary.json NEW.svg.
"""
from pathlib import Path
import argparse
import json


def draw(group):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 914 478" role="img">',
           '<title>VISOR training annotations by anatomical and screen side</title>',
           '<rect width="914" height="478" fill="#f2f6f6"/>',
           '<g font-family="system-ui,sans-serif">']

    def text(x,y,s,font=15,strong=430,color="#172e42",anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{font}" '
                   f'font-weight="{strong}" fill="{color}">{s}</text>')

    text(24,37,"VISOR   /   When body and screen sides disagree",23,650)
    text(24,65,"Count each contact once, or each dual frame once using its alphabetically first target.")
    for j,(key,title,kind) in enumerate([("single_support","Individual contacts","names"),
                                         ("pair_support","Two distinct contacts","name pairs")]):
        report = group[key]
        x = 22+441*j
        out.append(f'<rect x="{x}" y="86" width="427" height="329" fill="white" rx="10"/>')
        text(x+19,120,title,19,640)
        text(x+216,155,"Screen L",14,540,anchor="middle")
        text(x+344,155,"Screen R",14,540,anchor="middle")
        for i,n in enumerate(report["totals"]):
            row,col = divmod(i,2)
            u,v = x+154+col*128,164+row*68
            if not col:
                text(x+20,v+38,("Person's L","Person's R")[row])
            color = "#20646e" if row==col else "#933d24"
            out.append(f'<rect x="{u}" y="{v}" width="124" height="64" rx="4" fill="{color}"/>')
            text(u+62,v+40,f"{n:,}",23,610,"white","middle")
        text(x+20,333,f'{report["keys"]:,} {kind} overall',16,550)
        text(x+20,362,f'{report["four"]:,} present in all four cells',16,550)
        text(x+20,391,f'{report["different"]["person"]:,} with four distinct participant IDs',16,550)
    text(24,451,"Red indicates reversed hand order. Cell values count annotations in the training split.",15)
    return "\n".join(out+["</g>","</svg>",""])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary",type=Path)
    cli.add_argument("chart",type=Path)
    args = cli.parse_args()
    group = json.loads(args.summary.read_bytes())["total"]
    with args.chart.open("x") as f:
        f.write(draw(group))
