"""Draw the fixed MQ212 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ212 holding out knee order along the body axis</title>',
           '<desc>The same network makes two predictions. The direct score succeeds on more pairs across all three inputs.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"ASPset-510     /     TRAINING VIDEO      •      MQ212",16,sea,True)
    text(42,78,"Which knee is farther forward?",32,ink,True)
    text(42,110,"The model learned 3D joints and three other questions. Both views must be correct. Each row covers 273 pairs.",17,muted)
    bar(30,136,1040,283,"white",12)
    text(52,171,"Same model, different ways to read the answer",20,ink,True)
    for x,c,label in ((648,orange,"3D geometry"),(844,sea,"Direct score")):
        bar(x,156,15,15,c,3)
        text(x+23,171,label,16,ink,True)
    for j,(name,key) in enumerate([("Center selection","center"),("Largest box","largest"),
                                    ("Reference projection","projection")]):
        m = data[key]["methods"]
        y = 197+j*67
        text(52,y+26,name,17,ink,True)
        for i,(method,c) in enumerate([("geometry",orange),("direct",sea)]):
            n = m[method]["KB"]["both"]
            x = 280+3.4*n
            bar(280,y+i*23,x-280,18,c,2)
            text(x+11,y+15+i*23,n,17,c,True)
        text(1040,y+26,f'{data[key]["changes"]["direct"]["net"]:+} pairs',17,ink,True,"end")
    bar(30,438,1040,199,"white",12)
    text(52,476,"Center selection with other prediction rules",20,ink,True)
    for i,(label,key) in enumerate([("Copy ankle","copy"),("Additive rule","add"),
                                     ("All four labels","full_direct"),("Knee specialist","specialist")]):
        x = 166+249*i
        text(x,519,label,17,muted,True,"middle")
        text(x,564,data["center"]["methods"][key]["KB"]["both"],30,ink,True,"middle")
    text(52,607,"The first two rules use the same partially supervised model. The last two receive knee-order supervision.",16,muted)
    text(41,676,"13 held-out people, 21 pairs each. Reference projection is a diagnostic input. Question type is given.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
