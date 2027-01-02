"""Plot MQ179 control cells and the paired interaction from the public aggregate.

python3 -BI scripts/mq179_plot.py RESULTS COVERAGE NEW_SVG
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
    ET.SubElement(root,"title").text = "Does naming the object change the effect of occlusion?"
    ET.SubElement(root,"desc").text = "HICO training images, original proxy matches and differences by noun."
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
    txt(34,44,"Does naming the object change the effect of occlusion?",27,ink,True)
    scope = support["scope"]
    txt(34,76,f'HICO training images   /   {scope["paired"]} of {scope["all"]} images paired   /   '
              f'{scope["groups"]} noun groups   /   Original hand matches',17,muted)
    assert result["cells"] == ["QO","GO","QC","QT","GC","GT"]
    rows = [result["models"][k]["scopes"]["primary"]["methods"] for k in ("q4","q8")]
    colors = (blue,orange)
    def value(x):
        return f"{x:+d}" if x else "0"
    for j,(x,name) in enumerate(zip((34,560),("Qwen3.5-4B","Qwen3-VL-8B"))):
        rect(x,102,506,294,"#ffffff")
        txt(x+20,135,name,21,ink,True)
        for a,head in enumerate(("Object word","Readout","None","Control","Target","C − T")):
            txt(x+[20,153,258,329,398,467][a],170,head,14,muted,True,"middle" if a>1 else "start")
        line(x+20,181,x+486,181,"#ccdae3")
        for g,group in enumerate(("Named","Generic")):
            for i,k in enumerate("LR"):
                y = 212+g*87+i*34
                data = rows[j][k]
                label = ("Q","G")[g]
                if len(data["counts"]) != len(result["cells"]):
                    raise ValueError("missing retention totals")
                vals = dict(zip(result["cells"],data["counts"]))
                delta = vals[label+"C"]-vals[label+"T"]
                if delta != data[label]["net"]:
                    raise ValueError("inconsistent retention totals")
                if not i:
                    txt(x+20,y+16,group,17,ink,True)
                txt(x+153,y,("Select","Verify")[i],16,colors[i],True)
                for col,z in enumerate("OCT"):
                    txt(x+[258,329,398][col],y,vals[label+z],17,ink,False,"middle")
                txt(x+467,y,value(delta),17,colors[i],True,"middle")
            if not g:
                line(x+20,263,x+486,263,"#e2eaf0")
        txt(x+20,374,"C − T counts matches lost under the target mask, net.",14,muted)
    txt(34,437,"Additional effect for verification relative to selection",21,ink,True)
    txt(34,466,"Named minus generic change in C − T, in percentage points. Intervals resample noun groups.",16,muted)
    cs = [r["R"]["contrast"] for r in rows]
    extent = max(abs(b) for a in cs for b in [a["pp"],*a["interval_pp"]])
    bound = 5*max(1,math.ceil(extent/5))
    def axis(p):
        return int(round(462+255*p/bound))
    for t in (-bound,0,bound):
        x = axis(t)
        line(x,503,x,601,"#72859a" if not t else "#d8e1e6",1)
        txt(x,494,value(t),14,muted,False,"middle")
    for j,a in enumerate(cs):
        y = 528+j*53
        txt(34,y+6,("Qwen 4B","Qwen-VL 8B")[j],17,ink,True)
        lo,hi = a["interval_pp"]
        line(axis(lo),y,axis(hi),y,blue,4)
        for point in (lo,hi):
            line(axis(point),y-7,axis(point),y+7,blue,2)
        ET.SubElement(root,"circle",cx=str(axis(a["pp"])),cy=str(y),r="7",fill=ink)
        txt(748,y+5,f'{a["pp"]:+.2f}   [{lo:+.2f}, {hi:+.2f}]',16,ink,True)
        txt(1058,y+5,f'p = {a["holm"]:.3f}',15,muted,False,"end")
    line(34,620,1066,620,"#cad7e0")
    txt(34,650,"Positive values favour extra dependence on the named region. 95% intervals and Holm-adjusted p values.",15,muted)
    txt(34,678,"The target is an estimated foreground. Altered images and generic prompts have no new ground truth.",15,muted)
    return ET.tostring(root,encoding="unicode")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("results","support","out"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    with a.out.open("x") as f:
        print(draw(json.loads(a.results.read_bytes()),json.loads(a.support.read_bytes())),file=f)
