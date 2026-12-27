"""Reconstruct MQ84 anonymous training images and bind them to sealed historical L.

python -B scripts/mq84_prepare.py A B D C39 C43 I N H J83 M4 M8 T4 T8 NEW
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import checked, digest, dump, read
from mq34_views import settings
from mq43_views import hands, hand_binding, decode
from mq58_capture import views as old_views
from mq60_capture import views as new_views
from mq61_data import recover
from mq61_score import array
from mq77_inputs import SEALS, MODELS, MAP, seal, load, capture
from mq77_policy import require, sign, order
from mq83_predict import PRIOR
from mq83_score import BLIND
from mq84_views import PROTOCOL, PLAN, requests, SIZES
import mq84_views

MIRROR = ("dccda688c52f5b74bcf954d089b5466c3db2d4935f0c5efdb79f57a19186a4d7",
          "f68d586019eea63dd3cdf81dfce32ff71617387f9bd28f01fc3ff2efd541a2de")


def mirror(first, bank, prior, cap, old, mq61):
    mode, jobs, orders = hands(first, bank, prior, cap)
    require(mode == "full" and len(jobs) == 240, "mirror")
    s = load(mq61/"input/seal.json", PRIOR)
    path = mq61/"input/target.npz"
    require(digest(path) == s["files"][path.name], "target")
    data = array(path)
    items, complete, selected = [], [], []
    for i, (j, im, specs, slots) in enumerate(jobs):
        require(j == data["ids"][i] and orders[i]["original"] == data["h"][i], "order")
        slot = slots["original"]
        pair = []
        for spec in specs:
            if slot is not None and spec[0] in (f"act{slot}_0", f"act{slot}_1"):
                selected.append(len(complete))
                pair.append(spec)
            complete.append([j, im, spec])
        if slot is not None:
            require([spec[-1] for spec in pair] == [0, 1] and pair[0][2] == pair[1][2], "swaps")
            items.append(dict(i=i, im=im, specs=pair, panel="mirror", h=int(data["h"][i])))
    require(len(items) == SIZES[1] and len(complete) == 1224, "coverage")
    start = 4*(selected[0]//4)
    require(selected[1] == selected[0]+1 < start+4, "pilot batch")
    pilot = dict(batch=complete[start:start+4], scores={})
    hist = {}
    for k, pin in zip(MODELS, MIRROR):
        p = old/k
        seal(p, pin)
        require(load(p/"config.json")["binding"] == hand_binding(k, bank, cap, mode), "archive")
        records = checked(p, "logits.jsonl", "seal.json")
        decode(jobs, orders, records)
        action, choices = recover(jobs, p)
        np.testing.assert_array_equal(action, data[k])
        np.testing.assert_array_equal(choices, data[k+"_choice"])
        hist[k] = action[data["h"] != 0]
        np.testing.assert_array_equal(hist[k].reshape(-1, 10), [records[j]["scores"] for j in selected])
        pilot["scores"][k] = [r["scores"] for r in records[start:start+4]]
    return items, hist, pilot


def hico(root, pilot, bank, captures):
    folder = root/("geometry" if pilot else "pose")
    panel = "source" if pilot else "transfer"
    jobs = folder/"jobs.json"
    views = (old_views if pilot else new_views)(jobs)
    links = load(folder/"map.json", MAP[int(not pilot)])
    selected, items = [], []
    for i, link in enumerate(links):
        ref = link["refs"]["R"] if pilot else (link["action"] if link["count"] == 2 else None)
        if ref is None:
            continue
        j, left = ref
        im = views[j]
        require(im["i"] == i and im["points"][0][0] < im["points"][1][0], "photo")
        selected.append(j)
        items.append(dict(i=i, im=im, panel=panel, h=1-2*left))
        if pilot and len(items) == 4:
            break
    require(len(items) == (4 if pilot else SIZES[0]), "coverage")
    source = load(root/"score/seal.json", SEALS[1 if pilot else 2])
    hist = {}
    for k, folder in zip(MODELS, captures, strict=True):
        pin = source["source" if pilot else "captures"][k]
        z, _, rev = capture(folder, pin, k, jobs, len(views))
        require(settings(bank, k)["revision"] == rev, "backbone")
        records = read(folder/"scores.jsonl")
        for item, j in zip(items, selected):
            item.setdefault("old", records[j]["stamp"])
            require(item["old"] == records[j]["stamp"], "model input")
        hist[k] = z[selected]
    return items, hist


def run(first, bank, prior, cap, old, mq61, mid, last, prev, m4, m8, t4, t8, out):
    require(digest(PROTOCOL) == PLAN, "protocol")
    seal(prev/"blind", BLIND)
    source, orig = hico(mid, True, bank, (m4, m8))
    target, held = hico(last, False, bank, (t4, t8))
    other, hand, pilot = mirror(first, bank, prior, cap, old, mq61)
    rows = source + target + other
    require(len(set(r["im"]["sha"] for r in rows)) == len(rows), "overlap")
    for items, hist in ((source, orig), (target, held), (other, hand)):
        name = items[0]["panel"]
        meta = array(prev/f"blind/{name}.npz")
        ix = np.array([r["i"] for r in items])
        np.testing.assert_array_equal(ix, np.flatnonzero(meta["state"] == 3)[:len(items)])
        np.testing.assert_array_equal([r["h"] for r in items], meta["hand"][ix])
        for key in MODELS:
            d = array(prev/f"blind/{name}_{key}.npz")
            np.testing.assert_array_equal(sign(order(hist[key]).mean(1)), d["action"][ix])
    for i, r in enumerate(rows):
        _, stamp = requests(r)
        require(r.pop("old", stamp["L"]) == stamp["L"], "historical stamp")
        r["stamps"] = stamp
        if i % 50 == 0:
            print(i, len(rows), flush=True)
    out.mkdir()
    dump(out/"views.json", rows)
    dump(out/"pilot.json", pilot)
    np.savez(out/"history.npz", **{k: np.concatenate([orig[k], held[k], hand[k]]) for k in MODELS})
    dump(out/"seal.json", dict(plan=PLAN, views=digest(Path(mq84_views.__file__)),
                               reader=digest(Path(__file__)),
                               files={p.name: digest(p) for p in out.iterdir()}))
    print("prepared", len(rows), digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=14)
    run(*parser.parse_args().paths)
