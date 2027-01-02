"""Draw the fixed MQ200 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ200 automatic person selection on ASPset-510 training video</title>',
           '<desc>Compare body judgments, camera judgments and the impact of missing poses.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    table = data["summary"]["all"]
    text(42,39,"ASPset-510    /    TRAINING VIDEO     •     MQ200",16,sea,True)
    text(42,82,"Does the motion cue select the right person?",32,ink,True)
    text(42,116,"65 moments, 13 people. A pair counts only if both camera views are correct. Missing poses count as errors.",17)
    bar(32,145,1036,362,"white",12)
    text(58,181,"Selector",16,muted,True)
    text(296,181,"Body front / back",16,muted,True)
    text(596,181,"Camera depth",16,muted,True)
    text(993,181,"Incomplete pairs",16,muted,True,"end")
    names = (("largest","Largest box"),("contrast","Motion contrast"),("central","Nearest center"),
             ("first","First detection"),("arms","Arm extension"),("motion","Motion text"),
             ("person","Person text"))
    for i,(key,title) in enumerate(names):
        y = 223+42*i
        p = table[key]
        color = sea if i==0 else orange if i==1 else "#647f92"
        text(58,y,title,17,ink,i<2)
        for j,head in enumerate(("B","C")):
            x = 296+j*300
            n = p[head]["both"]
            bar(x,y-15,210,16,"#ebf0f3",3)
            bar(x,y-15,210*n/65,16,color,3)
            text(x+222,y,n,16,ink,True)
        text(993,y,p["B"]["incomplete"],17,color,True,"end")
    bar(32,526,1036,140,"white",12)
    a = table["contrast"]["B"]
    text(57,561,"Motion contrast vs. largest box",20,ink,True)
    text(57,591,f'On {a["common"]} jointly answerable pairs',16,muted)
    text(57,625,f'{a["old_common"]} → {a["new_common"]} correct',19,sea,True)
    text(418,591,"Across all 65 pairs",16,muted)
    text(418,625,f'+{a["gain"]} gains   /   −{a["loss"]} losses',19,orange,True)
    text(766,591,"Losses with no answer",16,muted)
    text(766,625,f'{a["loss"]-a["loss_common"]} of {a["loss"]}',19,orange,True)
    text(42,693,"The jointly answerable subset depends on the selector. The primary comparison retains all 65 pairs.",15,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
