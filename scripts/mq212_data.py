"""Build AB, AC, KC, KB in a fixed order from ten joint coordinates."""
from pathlib import Path
import numpy as np
from mq211_data import (training as prior,code as previous,sign,require,values,knees,
                        digest,sources,same,TRAIN,SEED,receipt,table,dump,seal,FROZEN)

PLAN = Path(__file__).resolve().parents[1]/"reports/mq212_queries/protocol.md"
PIN = "77d466fb6a32bbe63794cec59ca6cdafebb052c5520055c5409bbf477f821645"
JOINT = "b5cf5f856674f6a9835288968e647fef68e08bcf72fd71b42083bbf648ef0057"


def code():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN,JOINT]+sources("211_train","212_data")


def targets(q):
    return np.concatenate((values(q),knees(q)[...,::-1]),axis=-1)


def training(knee,torso,old):
    a = prior(knee,torso,old)
    y = targets(a["joints"])
    same(y[...,2:],a["y"][...,::-1])
    a["y"] = y
    a["support"]["target"] = ["AB","AC","KC","KB"]
    return a
