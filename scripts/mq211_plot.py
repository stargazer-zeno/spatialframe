"""Draw the fixed MQ211 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ211 transferring from ankles to knees</title>',
           '<desc>Compare knee judgments under three input conditions. Separate correct and reversed side changes from unnecessary changes.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"ASPset-510     /     TRAINING VIDEO      •      MQ211",16,sea,True)
    text(42,78,"Does the answer change with the joint?",32,ink,True)
    text(42,110,"The same two views are scored on body order and camera depth. Each prediction uses only one image.",17,muted)
    bar(30,136,1040,238,"white",12)
    text(52,172,"Knee questions correct in both views",20,ink,True)
    text(1045,172,"273 pairs per row",16,muted,False,"end")
    for x,label in zip([451,655,834,990],["Copy ankle","Use knee","Direct","Scalar only"]):
        text(x,207,label,16,muted,True,"middle")
    for i,(label,key) in enumerate([("Center selection","center"),("Largest box","largest"),
                                   ("Reference projection","projection")]):
        y = 243+37*i
        m = data[key]["methods"]
        text(52,y,label,17,ink,True)
        for x,method in zip([451,655,834,990],["copy","transfer","trained_direct","trained_scalar"]):
            text(x,y,m[method]["all_four"],19,sea if method=="transfer" else ink,True,"middle")
    text(52,354,"Copy and use knee share frozen weights. The last two columns use explicit knee-distance supervision.",15,muted)
    bar(30,392,1040,243,"white",12)
    text(52,429,"When should the frozen model switch sides?",20,ink,True)
    text(52,459,"Center selection, 546 images per question. Both joint answers must be correct to count a successful switch.",16,muted)
    for x,label in zip([52,370,590,822],["Question","Correct switches","Opposite switches","Unnecessary switches"]):
        text(x,499,label,16,muted,True)
    s = data["center"]["methods"]["transfer"]["switch"]
    for i,(name,k) in enumerate([("Body order","body"),("Camera depth","camera")]):
        u,v = s[k]["reverse"],s[k]["same"]
        y = 544+43*i
        text(52,y,name,18,ink,True)
        text(370,y,f'{u["right"]} / {u["n"]}',21,sea,True)
        text(590,y,f'{u["wrong"]} / {u["n"]}',21,orange,True)
        text(822,y,f'{v["changed"]} / {v["n"]}',21,orange,True)
    text(41,676,"Knee coordinates were supervised. The frozen model was trained to output ankle distances. Query types were given.",15,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
