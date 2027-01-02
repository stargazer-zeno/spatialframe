"""Score MQ179 using the previously sealed MQ178 training hit mask.

python -B scripts/mq179_score.py OLD BLIND PIN NEW_DIR
No reference decoder, option text or new labels are used here.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import seal
from mq77_policy import require
from mq175_lock import compact
from mq178_readout import frozen as previous
from mq178_score import versions as history
from mq179_readout import frozen, VOTES
import mq179_stats as stats

PRIOR = "42464b3855b63a005b06e3a96bddc505218e7ca9291d656701df367ad0d5d1ea"


def versions():
    return [PRIOR,digest(Path(__file__)),digest(Path(stats.__file__))]


def score(old, blind, pin, out):
    x = frozen(blind,pin)
    z = previous(old/"blind",VOTES)
    record = seal(old/"scored",PRIOR)
    require(record["parent"] == VOTES and record["code"] == history(), "source mask")
    with np.load(old/"scored/checks.npz",allow_pickle=False) as evidence:
        result = stats.evaluate(x,z,evidence["hits"],evidence["box"])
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
