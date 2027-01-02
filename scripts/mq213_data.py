"""Supply mq213_train with signed change and knee labels from training poses."""
from pathlib import Path
import numpy as np
from mq212_data import (training as prior,code as previous,sign,require,values,knees,
                        digest,sources,same,TRAIN,SEED,receipt,table,dump,seal,FROZEN)

PLAN = Path(__file__).resolve().parents[1]/"reports/mq213_switch/protocol.md"
PIN = "e42db9fb6daadbc35f86db3c8b5faa9ec7e49005bf02293559887c123f02cfdd"
JOINT = "4303988cb7c54234471c1e051c9252b9fe679f67b2a5c15c00ebfe421eea9729"


def code():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN,JOINT]+sources("212_train","213_data")


def targets(q):
    ankle,knee = sign(values(q)),sign(knees(q))
    return np.concatenate((-ankle*knee,knee),axis=-1)


def training(knee,torso,old):
    a = prior(knee,torso,old)
    y = targets(a["joints"])
    same(y[...,2:],sign(a["y"][...,[3,2]]))
    a["y"] = y
    a["support"]["target"] = ["change_B","change_C","knee_B","knee_C"]
    a["support"]["positives"] = (y>0).sum((0,1)).tolist()
    a["support"]["omitted"] = (y==0).sum((0,1)).tolist()
    return a
