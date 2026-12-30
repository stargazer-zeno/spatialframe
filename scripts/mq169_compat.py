"""MQ169 training-side check of joint vs limb midpoint depth, with no answers.

python -B scripts/mq169_compat.py RUNS NEW.json
Bind MQ33, MQ79, MQ80, MQ167 archives. Emit only availability and agreement.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, read
from mq31_chains import extract, select, separate
from mq66_predict import CAP
from mq77_inputs import load, seal
from mq79_axis import distance
from mq122_inputs import MAPS
from mq150_data import run, same
from mq161_evidence import depth_bank
from mq167_lock import frozen
from mq168_fit import TRAIN
from mq169_source import check, write
from mq169_joint import auto_pair, ordered_pair


def find(pattern, pin):
    path, = [x for x in pattern if (x/"seal.json").exists() and digest(x/"seal.json")==pin]
    return path, seal(path, pin)["files"]


def direct(maps, pair):
    """Independent check using anatomical order directly in both rasters."""
    _, h, w = maps.shape
    a, b = pair
    if a is None or b is None or a[0] == b[0] or np.hypot(
            a[0]-b[0], a[1]-b[1]) < max(8., .035*min(w, h)):
        return 0
    radius = max(1, round(.01*min(h,w)))

    def sample(slot, pt):
        x = min(w-1, int(np.rint(pt[0])))
        y = min(h-1, int(np.rint(pt[1])))
        if slot:
            x = w-1-x
        ys = range(max(0,y-radius), min(h,y+radius+1))
        xs = range(max(0,x-radius), min(w,x+radius+1))
        return float(np.median(maps[slot][np.ix_(ys,xs)]))

    ds = [sample(i,b)-sample(i,a) for i in range(2)]
    return int(min(ds)>1e-12)-int(max(ds)<-1e-12)


def compare(maps, pose, part, bank):
    size, centers, delta, order, _ = bank
    check(part in ("leg","foot") and maps.shape == (2,*size[::-1]), "source")
    body = extract(pose, size, "coco133")
    middle = select(body, size, part, "middle")[0]
    same(sorted(middle), centers)
    same(distance(maps, centers), delta)
    same(1 if middle[0][0] < middle[1][0] else -1, order)
    old = ordered_pair(maps, middle)
    same(old, direct(maps, middle))
    same(old, -ordered_pair(maps, middle[::-1]))
    joint = "ankle" if part=="foot" else "knee"
    pts = body[joint]
    new = auto_pair(maps, pose, joint, "left")
    same(new, direct(maps, pts))
    same(new, -auto_pair(maps, pose, joint, "right"))
    valid = separate(pts, size)
    flip = valid and (pts[0][0] < pts[1][0]) != (order==1)
    return part, old, new, valid, flip


def summarize(rows):
    def count(f):
        return sum(int(f(old,new,valid,flip)) for _,old,new,valid,flip in rows)
    values = dict(n=len(rows), unavailable=count(lambda a,b,v,h: not v),
                  unstable=count(lambda a,b,v,h: v and not b),
                  swapped=count(lambda a,b,v,h: h),
                  old_answered=count(lambda a,b,v,h: bool(a)),
                  new_answered=count(lambda a,b,v,h: bool(b)),
                  both=count(lambda a,b,v,h: bool(a*b)),
                  same=count(lambda a,b,v,h: a*b>0),
                  reverse=count(lambda a,b,v,h: a*b<0),
                  lost=count(lambda a,b,v,h: a and not b),
                  gained=count(lambda a,b,v,h: b and not a),
                  neither=count(lambda a,b,v,h: not a and not b))
    check(values["n"] == sum(values[k] for k in ("same","reverse","gained","lost","neither"))
          == sum(values[k] for k in ("new_answered","unavailable","unstable")), "partition")
    return values


def main(root, out):
    q = frozen(run(root,"167_semantic")/"blind", TRAIN)
    ledger = depth_bank(root)
    base = run(root,"79_axis")
    capture, files = find(base.glob("*_capture"), MAPS)
    lower, poses = find(root.glob("*_mq33_full/data"), CAP)
    check("raw.jsonl" in poses, "no poses")
    src = read(lower/"raw.jsonl")
    raw = {r["sha"]:r for r in src}
    check(len(raw)==len(src)==369, "frame population")
    requested = q["cost"][:,7] == 2
    check(sum(requested)==67 and set(q["sha"][requested]) <= ledger.keys(), "requests")
    index = {k:i for i,k in enumerate(q["sha"])}
    live = []
    for j,im in enumerate(load(base/"data/images.json")):
        key = im["sha"]
        i, row = index[key], raw[key]
        check(row["boxes"][0][2:] == im["size"] == ledger[key][0], "dimensions")
        f = f"maps/{j}.npy"
        check(f in files, "missing map")
        maps = np.load(capture/f, allow_pickle=False)
        data = compare(maps, row["joints"][0], str(q["part"][i]), ledger[key])
        if requested[i]:
            same(data[1], q["x"][i,0])
            same(bool(data[1]), q["kind"][i]=="depth")
            if data[1]:
                same(data[1]*ledger[key][4], q["full"][i,2])
            live.append(data)
    accepted = [r for r in live if r[1]]
    check([len(ledger),len(live),len(accepted)]==[91,67,64], "archive coverage")
    result = dict(archive=len(ledger), versions=dict(train=TRAIN, pose=CAP, depth=MAPS))
    for k, rows in (("request",live), ("accepted",accepted)):
        result[k] = {"all":summarize(rows)}
        for part in ("foot","leg"):
            result[k][part] = summarize([r for r in rows if r[0]==part])
        print(k, result[k])
    write(out, result)
    print("checked 91 depth map pairs and signed swaps on both arms",digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    cli = p.parse_args()
    main(cli.root, cli.out)
