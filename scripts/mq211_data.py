"""Construct the paired knee targets used by mq211_train, lock and score.

Re-use the sealed training pose tensor and only replace the last two regression
targets. The eight normalized image points and ten 3D joints remain unchanged.
"""
from pathlib import Path
import numpy as np
from mq81_data import JOINTS
from mq172_input import LABELS
from mq209_data import (training as original,code as base,sign,require,axes,values,
                        digest,sources,same,TRAIN,SEED,receipt,table,dump,seal)

PLAN = Path(__file__).resolve().parents[1]/"reports/mq211_joint/protocol.md"
PIN = "100d8cc863dbb27d494ab2a5679c05b583b62cc76b41ae86c6d83244faac9683"
FROZEN = "ef78723c31a476062e20ab076c724e2d6d37a37c06b0f71a14ca640975debd66"
BLIND = "5da40887a2b16b3490a4029664e0bb8de50201d244299716bbdfbf17adb96b27"


def code():
    require(digest(PLAN)==PIN,"protocol")
    return base()+[PIN,FROZEN]+sources("81_data","209_train","211_data")


def knees(q):
    _,n,_ = axes(q)
    d = q[...,9,:]-q[...,8,:]
    return np.stack(((d*n).sum(-1),-d[...,2]),-1)


def training(knee,torso,old):
    require(LABELS+JOINTS[2:]==("left_ankle","right_ankle","pelvis","neck","left_hip",
            "right_hip","left_shoulder","right_shoulder","left_knee","right_knee"),"joint order")
    a = original(knee,torso,old)
    q = a["joints"]
    same(a["y"],values(q))
    a["y"] = knees(q)
    # Independent evaluation of the knee displacement in the original slot.
    swap = q[...,[8,9,2,3,4,5,6,7,0,1],:]
    same(a["y"],values(swap))
    a["support"]["ankle_check_gap_mm"] = a["support"].pop("gap_mm")
    a["support"]["target"] = ["knee_body","knee_camera"]
    return a
