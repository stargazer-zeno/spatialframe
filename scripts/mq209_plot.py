"""Draw the fixed MQ209 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ209 predicted joints and direct readouts</title>',
           '<desc>Compare 3D geometry, its shared direct head, scalar-only training and the previous polynomial fit. Show body-axis interventions below.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"ASPset-510    /    TRAINING VIDEO     •     MQ209",16,sea,True)
    text(42,78,"Does recovering the joints improve both answers?",31,ink,True)
    text(42,112,"The same network predicts ten 3D joints and two answers. All results use the same automatically selected poses.",16,muted)
    bar(30,139,1040,280,"white",12)
    text(52,176,"Both questions correct in both views",20,ink,True)
    text(1000,176,"273 pairs",17,muted,True,"end")
    r = data["center"]
    q = r["sets"]["all"]["methods"]
    for i,(key,label,col) in enumerate((("old","Previous regression",muted),
            ("scalar","Scalar training only",muted),("direct","Joint training, direct",orange),
            ("geometry","Joint training, geometry",sea))):
        n = q[key]["all_four"]
        y = 218+41*i
        text(52,y,label,17,ink,i>=2)
        bar(319,y-18,585,21,"#e4eaec",4)
        bar(319,y-18,n/273*585,21,col,4)
        text(945,y,str(n),20,col,True)
    p = data["primary"]
    lo,hi = p["uncertainty"]["interval_pp"]
    text(52,391,f'Geometry minus direct    {p["macro_pp"]:+.2f} pp      •      95% interval by person    [{lo:+.2f}, {hi:+.2f}]',17,ink,True)
    bar(30,436,1040,204,"white",12)
    text(52,473,"Body order correct in both views",20,ink,True)
    text(52,502,"Replace one predicted quantity with its reference value. These interventions are for diagnosis only.",16,muted)
    diag = r["intervention"]
    for i,(key,label) in enumerate((("original","Both estimated"),("true_axis","Reference body axis"),
                                     ("true_displacement","Reference ankle displacement"))):
        x = [52,355,670][i]
        text(x,545,label,17,ink,True)
        text(x,599,f'{diag[key]["both"]} / 273',30,sea if i==0 else muted,True)
    text(40,677,"Each fold holds out one person. The clips have been used for development. No question-answering scores are inferred.",15,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
