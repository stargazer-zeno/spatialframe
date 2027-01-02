"""Draw the fixed MQ207 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ207 signed view derivative supervision</title>',
           '<desc>Camera order in both views. Compare five fits on the same poses when training excludes each test side.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"ASPset-510    /    TRAINING VIDEO     •     MQ207",16,sea,True)
    text(42,80,"Can a local turn teach the camera which foot is closer?",31,ink,True)
    text(42,114,"Nearest-center pose. Training excludes the evaluated side. Both images must be correct for a pair to count.",17,muted)
    bar(30,140,1040,407,"white",12)
    cols = [("all","All pairs",318),("reverse","Strong reversal",585),
            ("same","Strong agreement",840)]
    groups = data["center"]["other"]["sets"]
    text(52,187,"Training signal",18,ink,True)
    for key,label,x in cols:
        text(x,177,label,17,ink,True)
        text(x,201,str(groups[key]["n"])+" pairs",15,muted)
    for row,(method,label) in enumerate((("base","Original model"),("derivative","Signed derivative"),
        ("smooth","Zero derivative"),("shift","Shifted derivative"),("augment","Rotation augmentation"))):
        y = 250+60*row
        color = sea if row==1 else orange if row==4 else muted
        text(52,y,label,18,color,row in (1,4))
        for key,_,x in cols:
            q = groups[key]
            n = q["methods"][method]["both"]
            bar(x,y-17,150,19,"#e3e9ed",3)
            bar(x,y-17,150*n/q["n"],19,color,3)
            text(x+164,y,n,19,color,True)
    bar(30,568,1040,95,ink,12)
    p = data["primary"]
    a,b = p["uncertainty"]["interval_pp"]
    text(52,606,"Signed derivative minus original",19,"white",True)
    text(52,635,"All pairs, grouped by 13 people",16,"#dbe8ed")
    text(544,606,f'{p["macro_pp"]:+.2f} pp    [{a:+.2f}, {b:+.2f}]',22,"white",True)
    text(544,635,"Mean and 95% bootstrap interval by person",16,"#dbe8ed")
    text(40,693,"Bars show fractions within each group. The 52 remaining pairs contribute to the first column only.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
