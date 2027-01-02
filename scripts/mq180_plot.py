"""Plot paired success on ASPset training poses using public MQ180 files.

python3 -BI scripts/mq180_plot.py RESULTS SUPPORT NEW_SVG
"""
import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
import json


def draw(result, support):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1100", height="708",
                      viewBox="0 0 1100 708", role="img")
    ET.SubElement(root,"title").text = "Which reference limits paired performance?"
    ET.SubElement(root,"desc").text = "ASPset-510 paired camera and body order. All counts reference the same held-out poses."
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
    s = result["scopes"][result["primary"]]
    n = s["n"]
    m = s["methods"]
    b = m["B"]
    assert n==sum(r["n"] for r in s["subjects"])
    assert support["subjects"]==len(s["subjects"])==13
    txt(34,44,"When the camera order reverses, which reference fails?",26,ink,True)
    txt(34,77,f'ASPset-510 training poses   /   {n:,} left–right camera pairs   /   13 held-out people   /   Ideal 2D joints',16,muted)
    rect(34,102,494,285,"#ffffff")
    rect(544,102,522,285,"#ffffff")
    txt(56,137,"Correct in both views",20,ink,True)
    txt(56,165,"Quadratic model with body consistency",15,muted)
    for j,(label,t,c) in enumerate((("Body",b["both"][1],blue),("Camera",b["both"][0],orange),
                                   ("All four",b["joint"],ink))):
        y = 192+56*j
        txt(56,y+18,label,16,ink,True)
        rect(153,y,238,22,"#e3ebf1")
        rect(153,y,238*t/n,22,c)
        txt(506,y+18,f"{100*t/n:.2f}%",16,ink,True,"end")
    txt(56,364,f'Only {b["both"][0]:,} pairs pass both camera decisions.',15,muted)
    txt(565,137,"All four decisions correct",20,ink,True)
    for xx,label in [(565,"Training condition"),(888,"Pairs"),(1041,"Person mean")]:
        txt(xx,166,label,14,muted,False,"start" if xx==565 else "end")
    for i,(k,name) in enumerate((("Lin","Linear"),("Q","Quadratic"),("Shift","Shifted times"),
                                 ("Both","Both axes constrained"),("B","Body only"))):
        y = 201+i*37
        if k=="B":
            rect(556,y-23,498,34,"#e0f3f0")
        c = blue if k=="B" else ink
        txt(565,y,name,16,c,k=="B")
        txt(888,y,f'{m[k]["joint"]:,}',16,c,True,"end")
        txt(1041,y,f'{m[k]["macro_pct"]:.2f}%',16,c,True,"end")
    txt(34,429,"Body consistency versus ordinary quadratic regression",21,ink,True)
    lo,hi = b["test"]["interval_pp"]
    txt(34,461,f'Net correct pairs per person    /    Macro change {b["delta_pp"]:+.3f} pp    /    '
               f'95% person bootstrap [{lo:+.3f}, {hi:+.3f}] pp',16,muted)
    rows = s["subjects"]
    assert sum(r["delta"] for r in rows)==b["net"]
    scale = 90/max(1,max(abs(r["delta"]) for r in rows))
    baseline = 584 if min(r["delta"] for r in rows)>=0 else 547
    if baseline==547:
        scale *= .53
    line(35,baseline,1064,baseline,"#8ba0af")
    for i,row in enumerate(rows):
        x = 75+79*i
        v = row["delta"]
        dy = scale*v
        rect(x-16,min(baseline,baseline-dy),32,max(1,abs(dy)),blue if v>=0 else orange)
        txt(x,baseline-dy+(-9 if v>=0 else 16),f"{v:+d}" if v else "0",15,ink,True,"middle")
        txt(x,624,f"P{i+1:02d}",14,muted,False,"middle")
    line(34,642,1064,642,"#c9d7df")
    txt(34,675,f'{b["fixed"]} corrected, {b["harmed"]} lost. Camera scores stay fixed. Each test input contains one projected pose.',16,ink)
    return ET.tostring(root,encoding="unicode")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("results","support","out"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    with a.out.open("x") as f:
        print(draw(json.loads(a.results.read_bytes()),json.loads(a.support.read_bytes())),file=f)
