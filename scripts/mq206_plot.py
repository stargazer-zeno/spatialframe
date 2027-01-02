"""Draw the fixed MQ206 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ206 training view transfer</title>',
           '<desc>Camera order in both views. Compare including versus excluding the evaluated side during training, with strong reversals separated.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"ASPset-510    /    TRAINING VIDEO     •     MQ206",16,sea,True)
    text(42,80,"When the camera changes which foot is closer",32,ink,True)
    text(42,115,"Count a moment only if both views are correct. Each fold holds out one person and uses equal training counts.",16,muted)
    bar(30,140,1040,222,"white",12)
    text(52,178,"Pose source",17,ink,True)
    text(302,178,"Training includes this side",17,sea,True)
    text(671,178,"Training excludes this side",17,orange,True)
    for i,(key,label) in enumerate((("center","Nearest center"),("largest","Largest box"),("projection","Reference points"))):
        r = data[key]["sets"]["all"]
        y = 226+i*51
        text(52,y,label,18,ink,i==0)
        for x,m,color in ((302,"same",sea),(671,"other",orange)):
            val = r["methods"][m]["both"]
            bar(x,y-17,224,17,"#e3ebed",4)
            bar(x,y-17,val*224/r["n"],17,color,4)
            text(x+236,y,f'{val} / {r["n"]}',18,color,True)
    bar(30,378,1040,198,"white",12)
    for x,label in ((52,"Nearest center"),(334,"Moments"),(518,"Included"),(694,"Excluded"),(922,"Net")):
        text(x,414,label,17,ink,True,"start" if x==52 else "middle")
    for i,(key,label) in enumerate((("reverse","Strong reversal"),("same","Strong agreement"),("other","Remaining"))):
        y = 460+41*i
        q = data["center"]["sets"][key]
        text(52,y,label,17,ink,i==0)
        for x,num,col in ((334,q["n"],ink),(518,q["methods"]["same"]["both"],sea),
                          (694,q["methods"]["other"]["both"],orange),(922,f'{q["change"]["net"]:+d}',ink)):
            text(x,y,num,19,col,True,"middle")
    bar(30,592,1040,75,ink,12)
    p = data["primary"]
    a,b = p["uncertainty"]["interval_pp"]
    text(52,626,"Excluded minus included",19,"white",True)
    text(52,652,"Nearest center, all moments",16,"#dbe8ed")
    text(502,626,f'{p["macro_pp"]:+.2f} pp    [{a:+.2f}, {b:+.2f}]',22,"white",True)
    text(502,652,"Mean and 95% bootstrap interval by person",15,"#dbe8ed")
    text(40,696,"Each model sees the middle and one side camera in training. Side assignment is supplied only for scoring.",15,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
