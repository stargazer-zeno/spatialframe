"""Render MQ178 transfer, model costs and conflict strata from public counts.

python3 -BI scripts/mq178_plot.py RESULTS COVERAGE NEW_SVG
Differences are relative to the concurrent full-scene colour selector.
"""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import json


def draw(result, support):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1100", height="708",
                      viewBox="0 0 1100 708", role="img")
    ET.SubElement(root,"title").text = "Which hand is holding the object?"
    ET.SubElement(root,"desc").text = "HICO training transfer. Reference labels are HAKE holding proxies."
    ink, muted, blue, orange = "#172c41", "#415b72", "#026c78", "#b44c1d"
    def rect(x,y,w,h,c):
        ET.SubElement(root,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=c)
    def line(x1,y1,x2,y2,c,w=1):
        ET.SubElement(root,"line",x1=str(x1),y1=str(y1),x2=str(x2),y2=str(y2),stroke=c,
                      **{"stroke-width":str(w)})
    def txt(x,y,s,sz=16,c=ink,strong=False,align="start"):
        attrs = {"font-size":str(sz),"font-weight":"bold" if strong else "normal",
                 "font-family":"DejaVu Sans, sans-serif","text-anchor":align}
        ET.SubElement(root,"text",x=str(x),y=str(y),fill=c,**attrs).text = str(s)
    rect(0,0,1100,708,"#f4f7fa")
    txt(34,44,"Which hand is holding the object?",27,ink,True)
    txt(34,75,"HICO training images   /   HAKE side proxy   /   242 images   /   25 object names   /   128 paired wrists",16,muted)
    all_rows = result["scopes"]["all"]
    colors = (blue,orange)
    for j,m in enumerate(("q4","q8")):
        x = 32+526*j
        c = colors[j]
        rect(x,100,510,320,"white")
        txt(x+18,133,("Qwen3.5-4B","Qwen3-VL-8B")[j],20,c,True)
        txt(x+18,165,"Rule",15,muted)
        for col,lbl in enumerate(("Side","Joint","Inputs")):
            txt(x+277+col*83,165,lbl,15,muted,True,"middle")
        for i,(k,label) in enumerate((("L","Colour selection"),("N","Neutral names"),
                                      ("P","Geometry first"),("C","Geometry + colour"),
                                      ("R","Verify red"),("B","Verify blue"),("J","Both colours"))):
            yy = 196+34*i
            if k=="R":
                rect(x+8,yy-21,494,30,"#e2f0ee" if j==0 else "#fff1e5")
            txt(x+18,yy,k,16,c,True)
            txt(x+48,yy,label,16,ink,k=="R")
            vals = [all_rows[t]["models"][m][k]["correct"] for t in ("side","joint")]
            vals.append(support["models"][m]["work"][k]["calls"])
            for col,v in enumerate(vals):
                txt(x+277+col*83,yy,v,16,ink,k=="R","middle")
    txt(34,456,"Where did red verification change the side decision?",20,ink,True)
    txt(34,484,"Net change from L, split by agreement between colour selection and the geometry rule on paired wrists.",15,muted)
    for i,(key,title) in enumerate((("agree","Agree"),("oppose","Disagree"),("absent","No geometry vote"))):
        x = 34+i*350
        txt(x,519,title,17,ink,True)
        zero = x+136
        line(zero,530,zero,614,"#95abb7")
        for j,m in enumerate(("q4","q8")):
            r = result["partition"][m][key]
            n = r["side"]["net"]
            y = 556+j*42
            c = colors[j]
            txt(x,y,("4B","8B")[j],16,c,True)
            w = 10*n
            rect(zero+min(w,0),y-13,abs(w),12,c)
            txt(x+271,y,f'{n:+d} / {r["n"]}',15,c,True)
    txt(34,654,"Joint requires the correct side and a matching object box. The fixed box matches in 184 of 242 images.",15,muted)
    txt(34,681,"Inputs count model image-prompt pairs. Pose estimation and object detection have separate costs.",15,muted)
    return ET.tostring(root,encoding="unicode")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("results","support","out"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    with a.out.open("x") as f:
        print(draw(json.loads(a.results.read_bytes()),json.loads(a.support.read_bytes())),file=f)
