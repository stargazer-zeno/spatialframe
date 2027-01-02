"""Plot MQ177 control cells and the paired interaction from the public aggregate.

python3 -BI scripts/mq177_plot.py RESULTS COVERAGE NEW_SVG
All differences represent matches to the original reference, including controls.
"""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import math
import json


def draw(result, support):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1100", height="708",
                      viewBox="0 0 1100 708", role="img")
    ET.SubElement(root,"title").text = "Does verification depend on the question and the rings?"
    ET.SubElement(root,"desc").text = "Four matched cells and the red verification contrast on MirrorQA."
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
    txt(34,44,"Does verification depend on the question and the rings?",26,ink,True)
    group = support["scope"]
    txt(34,77,f'MirrorQA training archive   /   {group["n"]} questions   /   {group["linked"]} donor-linked groups',17,muted)
    rows = [result["models"][k]["scopes"]["primary"]["methods"] for k in ("q4","q8")]
    colors = (blue,orange)
    scale = max(1,max(abs(n) for r in rows for n in r["R"]["net"]))
    for idx,r in enumerate(rows):
        x = 32+idx*526
        color = colors[idx]
        rect(x,100,510,314,"white")
        txt(x+18,132,("Qwen3.5-4B","Qwen3-VL-8B")[idx],20,color,True)
        txt(x+18,168,"Question / rings",14,muted)
        txt(x+220,168,"L",15,muted,True,"middle")
        txt(x+272,168,"R",15,muted,True,"middle")
        txt(x+388,168,"Gain in matches",14,muted,False,"middle")
        line(x+383,183,x+383,390,"#8192a1")
        for j,name in enumerate(("Original / original","Other / original","Original / moved","Other / moved")):
            y = 210+j*54
            txt(x+18,y,name,15,ink,j==0)
            for k,a in enumerate(("L","R")):
                txt(x+220+k*52,y,r[a]["counts"][j],16,ink,False,"middle")
            gain = r["R"]["net"][j]
            length = 65*gain/scale
            rect(x+383+min(length,0),y-12,abs(length),11,color)
            txt(x+477,y,f"{gain:+d}",15,color,True,"middle")
    txt(34,450,"Interaction of interface, question and ring location",19,ink,True)
    txt(34,479,"Original minus other question gain, at original minus moved rings. Points with 95% grouped intervals.",15,muted)
    limits = [r["R"]["contrast"] for r in rows]
    bound = 5*max(1,math.ceil(max(abs(v) for r in limits for v in r["interval_pp"]+[r["pp"]])/5))
    for value in (-bound,-bound/2,0,bound/2,bound):
        x = 430+276*value/bound
        line(x,501,x,591,"#718498" if value==0 else "#d6e1e8",1.5)
        txt(x,613,f"{value:g}",14,muted,False,"middle")
    for idx,r in enumerate(limits):
        y = 523+idx*45
        c = colors[idx]
        txt(48,y+5,("4B","8B")[idx],18,c,True)
        low,high = [430+276*v/bound for v in r["interval_pp"]]
        line(low,y,high,y,c,3)
        for x in (low,high):
            line(x,y-5,x,y+5,c,2)
        ET.SubElement(root,"circle",cx=str(430+276*r["pp"]/bound),cy=str(y),r="6",fill=c)
        txt(755,y+5,f'{r["pp"]:+.2f} pp',16,c,True)
        txt(883,y+5,f'Holm p = {r["holm"]:.3f}',16,ink)
    txt(34,653,"L selects a ring colour. R verifies the red ring twice with swapped colours.",16,muted)
    txt(34,680,"Every cell uses the original answer. A different question may have no valid answer on this image.",15,muted)
    return ET.tostring(root,encoding="unicode")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("results","support","out"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    with a.out.open("x") as f:
        print(draw(json.loads(a.results.read_bytes()),json.loads(a.support.read_bytes())),file=f)
