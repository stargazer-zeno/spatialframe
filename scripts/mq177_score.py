"""Score MQ177 using the previously sealed MQ176 training hit mask.

python -B scripts/mq177_score.py OLD BLIND PIN NEW_DIR
No reference decoder, option text or new labels are used here.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import seal
from mq77_policy import require
from mq150_data import same
from mq175_lock import compact
from mq176_readout import frozen as previous
from mq176_score import versions as history
from mq177_readout import frozen, VOTES
import mq177_stats as stats

PRIOR = "b99e926ed6fd8c02153b0109521d20200f431cf186c2f79d8ff2e7832c3e2e33"


def versions():
    return [PRIOR,digest(Path(__file__)),digest(Path(stats.__file__))]


def score(old, blind, pin, out):
    x = frozen(blind,pin)
    z = previous(old/"blind",VOTES)
    record = seal(old/"scored",PRIOR)
    require(record["parent"] == VOTES and record["code"] == history(), "source mask")
    hits = np.load(old/"scored/hits.npy",allow_pickle=False)
    require(hits.dtype == bool and hits.shape == z["full"].shape == (609,2)
            and np.isin(z["full"],[-1,1]).all(), "historic decisions")
    same(hits.sum(0),[483,488])
    y = np.where(hits[:,0],z["full"][:,0],-z["full"][:,0])
    same(z["full"] == y[:,None],hits)
    result = stats.evaluate(x,y,z)
    out.mkdir()
    compact(out/"results.json",result)
    dump(out/"seal.json",dict(parent=pin,code=versions(),
         files={"results.json":digest(out/"results.json")}))
    for name,r in result["models"].items():
        for k,v in r["scopes"]["primary"]["methods"].items():
            print(name,k,v["counts"],v.get("contrast"))
    print("score seal",digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old","blind","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
