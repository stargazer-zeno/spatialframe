"""Merge sealed MQ178 captures into HICO training predictions, without answers.

python -B scripts/mq178_readout.py RUN PANEL_PIN Q4_PIN Q8_PIN NEW_DIR
Publishes aggregate costs and drift. Only observed training decisions are used.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq53_vision import CAP, RESERVE
from mq77_inputs import load, seal, MODELS
from mq77_policy import require, sign
from mq150_data import same, array
from mq176_capture import rotate, PILOT, WORDS
from mq176_views import REV, IDS, ARMS, scores
from mq178_capture import code
from mq178_roster import panel, versions, BASE, PROTOCOL
from mq178_views import N

FRESH = ("L","R","B","J")
METHODS = BASE+FRESH
NOTE = "e3fdabc7c5d482b4ebdc03b3eb65843724658160b43270c45826abe49c9a7956"


def signature():
    require(digest(PROTOCOL.with_name("conflict.md")) == NOTE, "secondary analysis")
    return dict(layout=versions(), supplement=NOTE, inference=code(), readout=digest(Path(__file__)))


def merge(votes, old_tokens, ix, h, margins, lengths):
    require(margins.shape == (len(ix),4) and lengths.shape == (len(ix),3)
            and np.isin(h,[-1,1]).all() and np.isfinite(margins).all() and (lengths>0).all()
            and len(set(ix))==len(ix), "dual coverage")
    all_votes = np.repeat(votes[:,0,None],4,axis=1)
    all_votes[ix] = sign(margins)*h[:,None]
    all_tokens = np.repeat(old_tokens[:,0,None],4,axis=1)
    all_tokens[ix] = np.column_stack((lengths,lengths[:,1]+lengths[:,2]))
    fees = np.column_stack((old_tokens,all_tokens))
    calls = 2*(fees>0).astype(int)
    calls[ix,-1] = 4
    return np.column_stack((votes,all_votes)),fees,calls


def replay(root, m, pin, parent, x, j):
    path = root/m
    info = seal(path,pin)
    require(info["parent"] == parent and info["code"] == code() and info["key"] == m
            and set(info["files"]) == {"scores.jsonl","pilot.json","config.json"}, "capture")
    cfg = load(path/"config.json")
    require(cfg["revision"] == REV[m] and cfg["seed"] == 20261225 and cfg["batch"] == 2
            and cfg["pixels"] == [65536,524288] and cfg["attention"] == "sdpa"
            and cfg["key"] == m and cfg["dtype"] == "bfloat16" and cfg["words"] == list(WORDS)
            and cfg["yesno"] == IDS[m] and cfg["cap"] == CAP[m]
            and cfg["free"] >= CAP[m]+RESERVE,"metadata")
    start,stats = load(path/"pilot.json"),info["stats"]
    rows,stamps = read(path/"scores.jsonl"),load(root/"panel/stamps.json")
    require(len(rows) == len(stamps) == stats["n"] == N and stats["inputs"] == 6*N
            and stats["peak_mib"] <= CAP[m] and start["n"] == PILOT and start["inputs"] == 6*PILOT,
            "completeness")
    colors,margins,lengths,times = [],[],[],[]
    for i,(r,stamp) in enumerate(zip(rows,stamps,strict=True)):
        values = r["values"]
        require(r["i"] == i and stamp == r["stamp"] and tuple(values) == rotate(i), "order")
        c,_,v = scores(values)
        for a in ARMS:
            z = values[a]
            require(z["grid"] == values["L"]["grid"] and z["grid"][0] == z["grid"][1]
                    and z["tokens"][0] == z["tokens"][1] > 0 and z["free_mib"] >= RESERVE
                    and z["seconds"] > 0 and np.isfinite(z["seconds"]), "grid and costs")
        colors.append(c)
        margins.append(v)
        lengths.append([sum(values[a]["tokens"]) for a in ARMS])
        times.append([values[a]["seconds"] for a in ARMS])
    raw,old = np.array(colors),x["color"][:,j]
    drift = abs(raw-old)
    change = sign(raw.mean(1)) != sign(old.mean(1))
    same(start["changes"],sum(change[:PILOT]))
    np.testing.assert_allclose(start["max_delta"],drift[:PILOT].max(),atol=1e-10)
    np.testing.assert_allclose(stats["forward_s"],np.sum(times),atol=1e-8)
    ix = x["ix"]
    same(sign(old.mean(1))*x["h"][ix],x["baseline"][ix,j,0])
    v,fee,calls = merge(x["baseline"][:,j],x["tokens"][:,j],ix,x["h"][ix],
                        np.array(margins),np.array(lengths))
    same(calls.sum(0),[354,484,354,114,354,354,354,354,610])
    same(v[ix,0] != v[ix,5],change)
    same(fee[ix,0],fee[ix,5])
    meta = dict(stats=stats,pilot=start,shared=sum(int(r["shared"]) for r in rows),
                changed=int(sum(change)),per_view_changed=int(sum((sign(raw)!=sign(old)).ravel())),
                max_abs=float(drift.max()),median_abs=float(np.median(drift)),
                seconds=dict(zip(ARMS,np.sum(times,0).tolist())),
                work={k:dict(calls=int(sum(calls[:,i])),tokens=int(sum(fee[:,i])),
                             dual_tokens=int(sum(fee[ix,i])),dual_calls=int(sum(calls[ix,i])))
                      for i,k in enumerate(METHODS)})
    return dict(votes=v,fee=fee,calls=calls,margins=np.array(margins)),meta


def freeze(root,parent,q4,q8,out):
    x = panel(root/"panel",parent)
    report = dict(scope=load(root/"panel/support.json"),models={})
    data = []
    for j,(m,pin) in enumerate(zip(MODELS,(q4,q8),strict=True)):
        z,meta = replay(root,m,pin,parent,x,j)
        data.append(z)
        report["models"][m] = meta
        print(m,"L changed",meta["changed"],"R costs",meta["work"]["R"])
    out.mkdir()
    dump(out/"coverage.json",report)
    np.savez_compressed(out/"votes.npz",**x,**{k:np.stack([z[k] for z in data],1) for k in data[0]})
    dump(out/"seal.json",dict(source=signature(),parent=parent,captures=[q4,q8],
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("decision seal",digest(out/"seal.json"))


def frozen(path,pin):
    require(seal(path,pin)["source"] == signature(), "source drift")
    return array(path/"votes.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","parent","q4","q8","out"):
        cli.add_argument(k,type=Path if k in ("root","out") else str)
    freeze(**vars(cli.parse_args()))
