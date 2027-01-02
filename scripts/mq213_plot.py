"""Draw the fixed MQ213 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ213 learning when to switch sides</title>',
           '<desc>Learned switching missed every reversal in the central selection. Direct prediction improves knee body order but loses on the full set of queries.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(42,38,"ASPset-510     /     TRAINING VIDEO      •      MQ213",16,sea,True)
    text(42,78,"When should the answer change?",32,ink,True)
    text(42,110,"Center selection, 13 people. In each pair both views must be correct. All methods share the same ankle answers.",16,muted)
    bar(30,136,1040,278,"white",12)
    text(52,171,"Pairs correct out of 273",20,ink,True)
    for x,c,label in ((544,sea,"Knee body order"),(810,ink,"All eight answers")):
        bar(x,156,15,15,c,3)
        text(x+23,171,label,16,ink,True)
    methods = data["center"]["methods"]
    for j,(name,key) in enumerate([("Copy ankle","copy"),("Learn to switch","switch"),
                                    ("Direct classifier","direct")]):
        m = methods[key]
        y = 197+j*67
        text(52,y+26,name,17,ink,True)
        for i,(n,c) in enumerate([(m["KB"]["both"],sea),(m["eight"],ink)]):
            x = 269+3.85*n
            bar(269,y+i*23,x-269,18,c,2)
            text(x+11,y+15+i*23,n,17,c,True)
    bar(30,433,1040,207,"white",12)
    text(52,470,"The switch classifier rarely changes the answer",20,ink,True)
    for x,h in zip([52,364,624,875],["Question","Reversals","Detected","False switches"]):
        text(x,509,h,17,muted,True)
    for i,(label,key) in enumerate([("Body order","body"),("Camera depth","camera")]):
        row = methods["switch"]["switch"][key]
        rev,stable = row["reverse"],row["same"]
        y = 555+44*i
        text(52,y,label,18,ink,True)
        text(364,y,f'{rev["n"]} / 546',19,ink,True)
        text(624,y,f'{rev["changed"]} / {rev["n"]}',19,orange,True)
        text(875,y,f'{stable["changed"]} / {stable["n"]}',19,orange,True)
    text(41,676,"Each reversal is one view where ankle and knee order differ. The classifier uses a fixed zero threshold on logits.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
