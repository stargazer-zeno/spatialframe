"""Build MQ69 staged training views and perform a source/target audit.

python -B scripts/mq69_data.py BASE MQ57 MQ60 MQ61 MQ62 MQ65 VISOR_TRAIN ROOT
No target answer file is read. Only the 84 source training rows carry labels.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, IMAGES
from mq16_fit import load, require
from mq22_contact import verify as visor
from mq23_transfer import verify
from mq30_data import plan, components
from mq57_panel import mirror
from mq61_score import array
from mq64_data import archive, color, STATES

PROTO = Path(__file__).resolve().parents[1]/"reports/mq69_agent/protocol.md"
TRAIN = "29f26b8ca7df7d1b15aaa065b8f53563e197e9c17f351e3113a2d6cdb02e80ff"
LOWER = "d90420466fb5c461f0247530d0a3a9524ea35a446c6f3841bd478a89b7d2783c"
VISOR = "fff9ef1b6b17329fb9ad0489536916ee6be423be3b782515d654a9c16ab33f5e"
PHOTOS = ("e964b92681f0030874b3aea1a8c1e20ba5d360cc51fbcbcdcdf563eb5d9320bd",
          "7155aaab5773655f8f8686cdd4d7f48ba3ee76e721585dcd5291ea3d0e814bd8")
KEYS = ("q4", "q8")


def seal(out, script, **meta):
    dump(out/"seal.json", dict(protocol=digest(PROTO), code=digest(Path(script)),
         files={p.name: digest(p) for p in out.iterdir() if p.is_file()}, **meta))


def check(path, script):
    meta = load(path/"seal.json")
    require(meta["protocol"] == digest(PROTO) and meta["code"] == digest(Path(script)), "version")
    verify(path, meta["files"])
    return meta


def pix(path, fingerprint):
    from PIL import Image
    require(digest(path) == fingerprint, "photo digest")
    with Image.open(path) as im:
        return im.size, sha256(im.convert("RGB").tobytes()).digest()


def separation(first, second, rows, train, ids):
    photos = []
    for panel, pin in zip((first, second), PHOTOS):
        f = panel/"blind/views.json"
        require(digest(f) == pin, "panel")
        photos.extend(load(f))
    source = {r["sha"] for r in photos}
    target = {rows[j]["sha"] for j in ids}
    require(len(source) == len(photos) == 354 and len(target) == len(ids) == 609
            and not source & target and set(train["sha"]) <= source, "duplicate or missing photo")
    x = {pix(Path(p["image"]), p["sha"]) for p in photos}
    y = {pix(IMAGES/"images"/rows[j]["name"], rows[j]["sha"]) for j in ids}
    require(not x & y and len(x) == 354, "pixel overlap")
    origins = {r["sha256"]: r["upstream_source"] for r in mirror()}
    return dict(hico=len(x), mirror=len(y), common_hash=0, common_rgb=0,
                unknown=sum(origins[s] == "unknown" for s in target))


def coverage(folder):
    require(digest(folder/"seal.json") == VISOR, "VISOR version")
    rows, _ = visor(folder)
    dual = [r for r in rows if len(r.get("targets", [])) == 2 and r["order"] is not None]
    return dict(frames=len(rows), people=len({r["person"] for r in rows}), dual=len(dual),
                dual_people=len({r["person"] for r in dual}), reversed_dual=sum(r["order"] == 1 for r in dual))


def options(v):
    return (v[:, :, 1]-v[:, :, 0])*np.array([1., -1.])


def palette(sha):
    return np.array([int(x[-1], 16) % 2 for x in sha])


def run(base, first, second, prior, direct, lower, contact, root):
    x, z, l = prior/"input", direct/"states", lower/"data"
    for p, pin in ((x, TRAIN), (z, STATES), (l, LOWER)):
        archive(p, pin)
    t, u = [array(x/(name+".npz")) for name in ("train", "target")]
    v = array(l/"common.npz")
    rows, idx, _, parts = plan(base)
    ids = np.r_[u["ids"], v["ids"]]
    group = components(rows, idx)[ids]
    require(len(set(ids)) == 609 and (parts[ids[:240]] == "hand").all()
            and np.array_equal(parts[ids[240:]], v["part"]), "population")
    np.testing.assert_array_equal(group, np.r_[u["cluster"], v["group"]])
    sha = np.array([rows[i]["sha"] for i in ids])
    np.testing.assert_array_equal(sha[240:], v["sha"])
    h = np.r_[u["h"], v["h"]]
    single = np.r_[np.where(abs(u["state"]) == 1, u["state"], 0), np.zeros(369)]
    require(not np.any(single*h) and sum(single != 0) == 41, "fallback")
    count = dict(Counter(parts[ids][h != 0].tolist()))
    require(count == {"hand": 184, "foot": 168, "leg": 83}, "coverage")
    fit = t["block"] == 0
    require(sum(fit) == 84 and sum(~fit) == 114 and len(set(t["sha"])) == 198 and
            set(t["noun"][fit]).isdisjoint(t["noun"][~fit]), "fit split")
    audit = dict(photos=separation(first, second, rows, t, ids), visor=coverage(contact),
                 paired=count, clusters=len(set(group)), single=int(sum(single != 0)))
    for k, mask in (("fit", fit), ("transfer", ~fit)):
        audit[k] = dict(n=int(sum(mask)), objects=len(set(t["noun"][mask])),
                        located=int(sum(mask & t["located"])), identity=int(sum(mask & (t["ref"] == t["h"]))))
    print(audit, flush=True)
    out = root/"data"
    out.mkdir()
    dump(out/"audit.json", audit)
    np.savez(out/"meta.npz", ids=ids, part=parts[ids], group=group)
    for k in KEYS:
        bank = array(l/(k+"_bank.npz"))
        screen = color(t[k])*[1., -1.]
        raw = options(array(z/(k+"_source.npz"))["logits"])
        for tag, mask in (("train", fit), ("held", ~fit)):
            extra = dict(y=t["y"][mask], ref=t["ref"][mask]) if tag == "train" else {}
            np.savez(out/(k+"_"+tag+".npz"), screen=screen[mask], direct=raw[mask],
                     j=palette(t["sha"][mask]), h=t["h"][mask], single=np.zeros(sum(mask)), **extra)
        # MQ65's frame columns already include the palette sign, but not the body order.
        obs = np.vstack([color(u[k])*[1., -1.], bank["frame"]])
        native = np.vstack([options(u[k+"_choice"]), bank["direct"]])
        np.savez(out/(k+"_mirror.npz"), screen=obs, direct=native, h=h, j=palette(sha), single=single)
    seal(out, __file__, inputs=[TRAIN, STATES, LOWER, VISOR])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "first", "second", "prior", "direct", "lower", "contact", "root"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
