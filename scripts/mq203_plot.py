"""Draw the fixed MQ203 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ203 person selection on ASPset-510 training video</title>',
           '<desc>Requiring a usable pose restores nineteen unanswered pairs for motion ranking. Eight of them become correct.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    rows = data["table"]
    text(42,39,"ASPset-510    /    TRAINING VIDEO     •     MQ203",16,sea,True)
    text(42,82,"Who can be measured, and who is selected?",32,ink,True)
    text(42,116,"65 moments, 13 people. Both camera views must be correct. A missing view counts as a failure.",18,muted)
    bar(30,145,1040,340,"white",12)
    for x,title in ((54,"Pool"),(220,"Selection"),(414,"Correct pairs"),(754,"Missing"),(902,"Also aligned")):
        text(x,179,title,17,ink,True)
    text(414,201,"Body direction",14,muted)
    text(754,201,"Pairs",14,muted)
    text(902,201,"Both views",14,muted)
    scale = 275/65
    for k,method in enumerate(("largest","contrast","central")):
        for j,prefix in enumerate(("","valid_")):
            i = j*3+k
            rec = rows[prefix+method]["heads"]["B"]
            score = rec["both"]
            color = sea if j else muted
            y = 237+i*43+10*j
            if k==1:
                bar(42,y-26,1012,37,"#e9f5f1",5)
            text(54,y,("Usable only" if j else "All people"),16,color)
            text(220,y,("Largest box","Motion score","Central box")[k],17,ink,k==1)
            bar(414,y-16,275,16,"#e1e8eb",3)
            bar(414,y-16,score*scale,16,color,3)
            text(424+score*scale,y,score,17,color,True)
            text(784,y,rec["incomplete"],18,orange if rec["incomplete"] else muted,True,"middle")
            text(947,y,rec["bound"],18,ink,True,"middle")
    bar(30,505,1040,147,"#142d45",12)
    text(55,541,"MOTION SCORE    /    PREVIOUSLY INCOMPLETE PAIRS",16,"#b6ded8",True)
    old = data["old_support"]
    for x,k,label in ((55,"restored","now answered"),(394,"restored_correct","both views correct"),
                      (739,"restored_wrong","still missed")):
        text(x,591,old[k],34,"white",True)
        text(x,623,label,18,"#edf4f7")
    text(42,688,"Alignment is a reference-position check, used only after selection. All six rows keep the same 65 moments.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
