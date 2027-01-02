"""Draw the fixed MQ201 comparisons. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange = "#142d45","#435f75","#087766","#b34226"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ201 knee localization on ASPset-510 training video</title>',
           '<desc>Knee localization gains did not translate into additional correct pairs for the body axis.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    table = data["summary"]["all"]
    text(42,39,"ASPset-510    /    TRAINING VIDEO     •     MQ201",16,sea,True)
    text(42,82,"Can a second pose estimate help?",34,ink,True)
    text(42,116,"13 people, 65 moments. Both camera views must be right. Unanswered views count as errors.",18,muted)
    bar(30,145,1040,330,"#ffffff",12)
    for x,s in ((55,"Measurement"),(332,"Knee error per view"),(682,"Body"),(806,"Camera"),(931,"Control")):
        text(x,180,s,18,ink,True)
    text(332,207,"Closer  /  farther from projection",15,muted)
    for x in (682,806,931):
        text(x,207,"Pairs / 65",15,muted)
    keys = ("original","knees","flip_only","all_pairs","tight_knees")
    names = ("Original","Knee average","Mirrored knees","Eight-point average","Tighter crop average")
    for i,(key,label) in enumerate(zip(keys,names)):
        y = 249+48*i
        if i==1:
            bar(42,y-29,1015,44,"#e3f4ef",6)
        text(55,y,label,18,sea if i==1 else ink,i==1)
        a = data["distance"][key]["all"]
        if i:
            w = 2*a["improved"]
            bar(332,y-19,w,25,sea)
            bar(332+w,y-19,260-w,25,orange)
            text(345,y,a["improved"],16,"white",True)
            text(579,y,a["worse"],16,"white",True,"end")
        else:
            text(332,y,"Reference for each change",16,muted)
        for x,k in zip((704,836,961),"BCL"):
            b = table[key][k]["both"]
            text(x,y,b,21,ink if b==table["original"][k]["both"] else
                 sea if b>table["original"][k]["both"] else orange,True)
    bar(30,497,1040,155,"#142d45",12)
    text(55,535,"PRIMARY COMPARISON    /    ORIGINAL AND MIRRORED KNEES AVERAGED",16,"#b6ded8",True)
    a = table["knees"]["B"]
    for x,val,label in [(55,a["changed_views"],"views changed"),(323,a["changed_pairs"],"moment affected"),
                        (594,a["gain"],"pairs gained"),(850,a["loss"],"pairs lost")]:
        text(x,588,val,34,"white",True)
        text(x,625,label,18,"#edf4f7")
    text(42,688,"Knee error averages the two same-side distances in pixels. Camera and control use camera depth.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    src,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(src.read_text())))
