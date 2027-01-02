"""Draw the fixed MQ198 pose comparison. Use RESULTS.json NEW.svg."""
from pathlib import Path
import json
import sys
from html import escape


def plot(data):
    ink,muted,sea,orange,grey = "#142d45","#435f75","#087766","#b34226","#b3c6d0"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="708" viewBox="0 0 1100 708">',
           '<title>MQ198 paired outcomes on ASPset-510 training video</title>',
           '<desc>Paired successes by reference frame, pose source and position agreement.</desc>',
           '<rect width="1100" height="708" fill="#f3f6f7"/>']

    def text(x,y,label,sz=17,col=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" '
                   f'fill="{col}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(x,y,w,h,color,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    text(40,40,"ASPset-510   /   TRAINING VIDEO     •     13 HELD-OUT PEOPLE     /     MQ198",15,sea,True)
    text(40,85,"Which judgments survive automatic pose estimation?",32,ink,True)
    text(40,117,"65 moments, two cameras each. Both views must be correct. Missing responses count as failures.",18)
    bar(34,145,1032,202,"#ffffff",12)
    text(60,181,"Correct pairs out of 65",20,ink,True)
    for i,(color,name) in enumerate(((grey,"Projected joints"),(sea,"Largest box"))):
        bar(634+i*206,167,16,16,color,2)
        text(660+i*206,181,name,16)
    for i,(key,title) in enumerate((("C","Camera depth"),("B","Body front / back"))):
        row = data["counts"]["all"]
        y = 206+68*i
        text(60,y+27,title,18,ink,True)
        for j,name in enumerate(("reference","largest")):
            n = row[name]["heads"][key]["both"]
            width = 640*n/65
            bar(272,y+j*22,640,17,"#edf2f5",3)
            bar(272,y+j*22,width,17,[grey,sea][j],3)
            text(280+width,y+14+j*22,n,15,ink,True)
        d = row["largest"]["vs_reference"][key]
        text(1020,y+27,f'{d["gain"]-d["loss"]:+d}',23,orange if i else sea,True,"end")
    bar(34,365,1032,240,"#ffffff",12)
    text(60,402,"Where did the paired decisions change?",20,ink,True)
    text(60,433,"Location agreement",16,muted)
    text(352,433,"Pairs",16,muted,False,"end")
    text(468,433,"Camera depth",16,ink,True)
    text(797,433,"Body front / back",16,ink,True)
    for i,(tag,title) in enumerate((("aligned","Both aligned"),("conflict","At least one conflict"),
                                     ("uncertain","Uncertain"))):
        row = data["location"]["largest"][tag]["performance"]
        y = 470+39*i
        text(60,y,title)
        text(352,y,row["n"],17,ink,True,"end")
        for j,key in enumerate(("C","B")):
            anchor = 545+j*335
            d = row["vs_reference"][key]
            lost,gain = d["loss"],d["gain"]
            bar(anchor-lost*11,y-14,11*lost,16,orange)
            bar(anchor,y-14,11*gain,16,sea)
            bar(anchor-1,y-19,2,26,ink)
            text(anchor-11*lost-9,y,f'−{lost}' if lost else '0',16,orange,True,"end")
            text(anchor+11*gain+9,y,f'+{gain}' if gain else '0',16,sea,True)
    text(60,582,"Post-scoring location checks are proxies for identity.",16,muted)
    text(736,582,"Lost pairs",16,orange,True)
    text(908,582,"Gained pairs",16,sea,True)
    est = data["primary"]
    lo,hi = est["uncertainty"]["interval_pp"]
    text(42,647,f'Camera depth    {est["macro_pp"]:+.2f} pp     /     Person bootstrap 95% interval    [{lo:+.2f}, {hi:+.2f}] pp',20,ink,True)
    text(42,681,"Exploratory within-training comparison. The body target differs from the camera target.",16,muted)
    return "\n".join(svg+["</svg>",""])


if __name__=="__main__":
    source,out = map(Path,sys.argv[1:])
    with out.open("x") as stream:
        stream.write(plot(json.loads(source.read_text())))
