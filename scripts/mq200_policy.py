"""Single-image actor policies for mq200_capture. No target or camera inputs."""
from math import floor,ceil
import numpy as np
from PIL import Image
from mq180_data import require

TEXTS = ("a photo of a person in motion","a photo of a person standing still","a photo of a person")
ROUTES = ("largest","central","first","motion","person","arms","contrast")
UPPER = (5,6,7,8,9,10,11,12)


def crop(im,box):
    x,y,u,v = box
    require(0<=x<u<=im.width and 0<=y<v<=im.height and im.mode=="RGB","box")
    bounds = [floor(x),floor(y),ceil(u),ceil(v)]
    p = im.crop(bounds)
    a = max(p.size)
    square = Image.new("RGB",(a,a),(128,128,128))
    square.paste(p,((a-p.width)//2,(a-p.height)//2))
    return square,bounds


def arm(joints,size):
    a = np.asarray(joints,float)[list(UPPER)]
    pts = a[:,:2]
    if not (np.isfinite(a).all() and (a[:,2]>=.5).all() and ((pts>=0)&(pts<size)).all()):
        return None
    shoulder,elbow,wrist,hip = pts.reshape(4,2,2)
    down = hip.mean(0)-shoulder.mean(0)
    s = np.linalg.norm(down)
    top = np.linalg.norm(elbow-shoulder,axis=1)
    fore = np.linalg.norm(wrist-elbow,axis=1)
    if s<=0 or (top<=0).any() or (fore<=0).any():
        return None
    return float((1-((wrist-shoulder)@(down/s))/(top+fore)).mean())


def choose(scores,fallback):
    require(len(scores)>0 and 1<=fallback<=len(scores),"candidate count")
    if any(v is None for v in scores):
        return [fallback,"incomplete"]
    require(np.isfinite(scores).all(),"nonfinite")
    wins = np.flatnonzero(np.asarray(scores)==max(scores))
    return [int(wins[0])+1,"unique"] if len(wins)==1 else [fallback,"tie"]


def policy(original,upper,logits):
    require(logits.shape==(len(upper),3) and np.isfinite(logits).all(),"scores")
    choices = {k:original[k] for k in ROUTES[:3]}
    require(all(1<=item[0]<=len(upper) for item in choices.values()),"index")
    for key,v in zip(ROUTES[3:],(logits[:,0],logits[:,2],upper,
                      logits[:,0]-logits[:,1]),strict=True):
        choices[key] = choose(v,choices["largest"][0])
    return choices
