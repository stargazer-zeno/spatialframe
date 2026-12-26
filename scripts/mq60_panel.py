"""Freeze the MQ60 HICO training sample. No label feeds the rank or input files."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_join import training, interactions
from mq23_transfer import verify
from mq38_source import read, rebuild
from mq57_panel import mirror, REV, REPO
from mq57_prepare import PANEL

META = "633a49ff444c883c35cfbb38852616fca7150b20b6752d75156753078816de07"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq60_transfer/protocol.md"


def select(pool):
    groups = defaultdict(list)
    for r in pool:
        groups[r["name"]].append(r)
    def priority(r):
        return sha256(f"20261226:{r['photo']}:{r['name']}:{r['person']}".encode()).digest()
    def size(k):
        return len({r["sha"] for r in groups[k]}), k
    seen, picked = set(), []
    for k in sorted(groups, key=size):
        n = 0
        for r in sorted(groups[k], key=priority):
            if r["sha"] in seen:
                continue
            picked.append(r)
            seen.add(r["sha"])
            n += 1
            if n == 16:
                break
    return picked


def run(old, original, hake, halpe, out):
    verify(old, {"hico_meta.json": META, "panel/rows.json": PANEL})
    hub = load(old/"hico_meta.json")
    require(hub["sha"] == REV and hub["id"] == REPO and not hub["gated"], "revision")
    files = {training(Path(f["rfilename"]).name): f for f in hub["siblings"]
             if f["rfilename"].endswith(".jpg")}
    previous = load(old/"panel/rows.json")
    exclude = {r["sha256"] for r in mirror()} | {r["sha"] for r in previous}
    names = {r["name"] for r in previous}
    source = read(hake, halpe)
    rows, _ = rebuild(source, original/"main", "main")
    people, hoi, examples = source
    links = ((name, t) for name, im in examples.items() for t in
             interactions(im["labels"], hoi, people.get(training(name), []), Counter(), 0))
    pool = []
    for r, (name, t) in zip(rows, links, strict=True):
        p = t["pose"]
        require(name == r["photo"] and r["person"] == p["person"] and
                all(r[k] == t[k] for k in ("name", "side", "obj")), "person join")
        f = files[name]
        key = f["lfs"]["sha256"]
        if key not in exclude and r["name"] not in names:
            require(f["lfs"]["size"] == f["size"], "lfs")
            pool.append(dict(r, sha=key, path=f["rfilename"], human=t["human"],
                             points=p["points"], bytes=f["size"]))
    require((len(files), len(rows), len(pool), len({r["sha"] for r in pool}),
             len({r["name"] for r in pool})) == (38118, 4657, 1085, 1068, 25), "scope")
    chosen = select(pool)
    blind = [dict(path=r["path"], bytes=r["bytes"], sha=r["sha"], name=r["name"],
                  person=r["human"], size=r["size"]) for r in chosen]
    truth = [dict(sha=r["sha"], side=r["side"], person_id=r["person"], wrist=r["wrist"],
                  points=r["points"]) for r in chosen]
    out.mkdir()
    dump(out/"rows.json", blind)
    dump(out/"truth.json", truth)
    summary = dict(source=len(rows), pool=len(pool), images=len(blind),
                   nouns=Counter(r["name"] for r in blind), revision=REV,
                   bytes=sum(r["bytes"] for r in blind), rows=digest(out/"rows.json"))
    print(summary)
    dump(out/"coverage.json", summary)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PROTOCOL),
                               files={k: digest(out/k) for k in ("rows.json", "truth.json", "coverage.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "original", "hake", "halpe", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
