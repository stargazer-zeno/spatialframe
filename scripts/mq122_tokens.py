"""Offline MQ122 Qwen input-token ledger, no labels, scores or weight loading.

From the project root: python -B scripts/mq122_tokens.py build RUNS MODELS TABLE
then python -B scripts/mq122_tokens.py bill TABLE SELECTED_ROWS OUTPUT.
The private table covers old and recovered anonymous pairs and both direct
orders. The bill selects exactly the paid rows. Counts exclude padding.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from mq8_data import digest, dump, read

KEYS = ("q4", "q8")
PIN = {
    "62q4": "14ab69980cf6c67baae6984cf1da4065c70c2957c30a4b16e14877454339b567",
    "62q8": "6a95f32e6bf4686eac245a1a41b0336b3fd40f07569d1ddf6369aadde975cee3",
    "84q4": "0f840a61c9d76a106f1b99ca02fb267cd229745c01978bdd6b23902927c8f0fc",
    "84q8": "36b01e5ebbf1e41c198d8e144f44fb43d6e3197e532f2349f4b3901fffcfd5b8",
    "113q4": "98804b9e17f2a02b65929d50952261fe17e9d65b137da4adbf3ed36b838a8d9f",
    "113q8": "44f9918a93f91f1341891f7233f2b3b7eeb26eb1a1cc7fd5fe591d88f9bee770",
    "62": "42b647759003d8028bed2bf730beade0955244f8910fc28ba51306db64b1b8b7",
    "84": "484c736d0d47881dea10f0817096b9b8c1b47e44c4e1a7ad70af52296fb461a8",
    "91": "2a90eb33cf5e66751db06e147f626236b4ff20661772c6d8b17fce881e490b64",
    "33": "1ee941ebe7e70bdf69ec03261df15649704b84ecbad9d3b21137d282b648ce10",
    "39": "a2a18dae3500a380b4ce86b6271d2be76709e31fb61cb5a771af6247738471ea",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def one(root, pattern):
    path, = root.glob(pattern)
    return path


def verified(folder, pin):
    path = folder / "seal.json"
    check(digest(path) == PIN[pin], "archive " + pin)
    seal = json.loads(path.read_bytes())

    def load(name):
        p = folder / name
        check(digest(p) == (seal["jobs"] if pin == "62" else seal["files"][name]), name)
        return read(p) if name.endswith("jsonl") else json.loads(p.read_bytes())
    return load


def panel(root):
    rows = verified(one(root, "*_mq91_internvl/inputs"), "91")("rows.json")
    table = {r["photo"]["sha"]: {k: r[k] for k in ("i", "photo", "question", "options", "part", "xy")}
             for r in rows}
    check(len(table) == len({r["i"] for r in rows}) == len(rows) == 609, "roster")
    for code, pattern in (("33", "20261226T101923Z*_mq33_full/data"), ("39", "*_mq39_full/data")):
        load = verified(one(root, pattern), code)
        for a, b, c in zip(*(load(t + ".jsonl") for t in ("raw", "diagnostics", "anonymous")), strict=True):
            row = table[a["sha"]]
            check((row["part"] == "hand") == (code == "39") and "alt" not in row, "binding")
            if code == "39":
                xy = c["track"] if b["choices"]["track"]["recovery"] else []
            else:
                xy = c["question"]["middle"]
            row["alt"] = [] if row["xy"] else xy
    check(sum(bool(r["alt"]) for r in table.values()) == 42, "recovery")
    return table


def logged(root, cfg, table):
    """Bind raw token lengths to the exact RGB and prompt fingerprints."""
    hands = verified(one(root, "*_mq62_privileged/views"), "62")("jobs.json")
    views = verified(one(root, "*_mq84_timing/data"), "84")("views.json")
    ids = {r["i"]: sha for sha, r in table.items()}
    out = {}

    def put(sha, kind, key, source, tokens, stamp):
        row = out.setdefault((sha, kind), dict(source=source, stamp=stamp))
        check(stamp == row["stamp"] and source == row["source"] and key not in row
              and len(tokens) == 2 and min(tokens) > 0, "log binding")
        row[key] = tokens

    for key in KEYS:
        for number, pattern in (("62", f"*_mq62_{key}_train/run"),
                                ("84", f"*_mq84_timing/*_capture/{key}"),
                                ("113", f"*_mq113_limbs/{key}_raw")):
            load = verified(one(root, pattern), number+key)
            context = load("config.json")
            check(all(context[k] == cfg[key][k] for k in
                      ("revision", "model", "pixels", "ids", "torch", "transformers")), "capture config")
            for entry in load("scores.jsonl"):
                i = entry["i"]
                if number == "62":
                    put(hands[i]["sha"], "direct", key, "MQ62", entry["tokens"], entry["stamp"])
                elif number == "84":
                    if entry["panel"] == "mirror":
                        v = views[entry["index"]]
                        check(v["panel"] == "mirror" and v["i"] == i, "MQ84 index")
                        put(v["im"]["sha"], "original", key, "MQ84",
                            entry["arms"]["L"]["tokens"], v["stamps"]["L"])
                else:
                    v = entry["values"]["F"]
                    put(ids[i], "original", key, "MQ113", v["tokens"], v["stamps"])
    check(Counter(r["source"] for r in out.values()) == dict(MQ62=240, MQ84=184, MQ113=251),
          "logged coverage")
    return out


def build(root, models, out):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    import torch
    from mq33_inputs import image
    from mq34_views import specifications, render
    from mq34_vlm import processor, settings
    from mq57_capture import batch

    torch.set_num_threads(1)
    teacher = one(root, "*_mirrorqa_teacher")
    cfg = {k: settings(teacher, k) for k in KEYS}
    table = panel(root)
    logs = logged(root, cfg, table)
    print("Logged pairs", len(logs), flush=True)
    pro = {k: processor(models, cfg[k]) for k in KEYS}
    meta = {}
    for k in KEYS:
        size = pro[k].image_processor.size
        check([size["shortest_edge"], size["longest_edge"]] == cfg[k]["pixels"]
              == [65536, 524288], "pixel limits")
        meta[k] = {s: cfg[k][s] for s in ("revision", "model", "pixels", "transformers", "torch")}
    rows, tally, repeats = [], Counter(), Counter()
    for sha, r in table.items():
        im = image(r["photo"])
        specs, _ = specifications(r, r["part"], {"pair": r["xy"] or r["alt"]})
        t = dict(i=r["i"], sha=sha, part=r["part"], costs={})
        for start in range(0, len(specs), 2):
            kind = "direct" if not start else "original" if r["xy"] else "restored"
            items = [(render(im, s), s[1]) for s in specs[start:start+2]]
            prior = logs.pop((sha, kind), None)
            if prior:
                check([[sha256(x.tobytes()).hexdigest(), sha256(q.encode()).hexdigest()]
                       for x, q in items] == prior["stamp"], "RGB or prompt mismatch")
            source = prior["source"] if prior else "processor"
            cost = dict(source=source)
            for k in KEYS:
                if prior:
                    cost[k] = prior[k]
                if not prior or repeats[source] < 4:
                    pack = batch(pro[k], items)
                    n = pack["attention_mask"].sum(1).tolist()
                    check(len(n) == 2 and min(n) > 0 and pack["input_ids"].device.type == "cpu",
                          "CPU lengths")
                    check(not prior or n == prior[k], "log vs processor")
                    cost[k] = n
                    del pack
            if prior:
                repeats[source] += 1
            t["costs"][kind] = cost
            tally[kind, source] += 1
        rows.append(t)
        if len(rows) % 100 == 0:
            print("Rows", len(rows), flush=True)
    check(not logs and tally == {("direct", "MQ62"): 240, ("direct", "processor"): 369,
          ("original", "MQ84"): 184, ("original", "MQ113"): 251,
          ("restored", "processor"): 42}, "row coverage")
    dump(out, dict(code=digest(Path(__file__)), metadata=meta, inputs=PIN, rows=rows))
    print("Table", out, digest(out), tally, flush=True)


def bill(table, selected, out):
    data = json.loads(table.read_bytes())
    rows = {r["i"]: r for r in data["rows"]}
    check(data["inputs"] == PIN and data["code"] == digest(Path(__file__)), "table version")
    groups, total = {}, Counter()
    for r in json.loads(selected.read_bytes()):
        saved = rows.pop(r["i"])
        check(all(saved[k] == r[k] for k in ("sha", "part")), "selection")
        kind = r["kind"]
        cost = saved["costs"].get(kind)
        check(kind in ("original", "restored", "direct") if cost else
              kind in ("geometry", "depth", "single"), "missing observation")
        item = Counter(rows=1, inputs=2 if cost else 0)
        if cost:
            item["logged" if cost["source"] != "processor" else "rebuilt"] = 2
            for key in KEYS:
                item[key] = sum(cost[key])
        total.update(item)
        groups.setdefault(kind, Counter()).update(item)
    check(not rows and total["rows"] == 609 and total["inputs"] == total["logged"]+total["rebuilt"],
          "incomplete ledger")
    result = dict(total=total, by_route=groups, code=data["code"], metadata=data["metadata"],
                  selected=digest(selected), table=digest(table))
    dump(out, result)
    print(out, json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "bill"))
    cli.add_argument("paths", type=Path, nargs=3)
    args = cli.parse_args()
    (build if args.action == "build" else bill)(*args.paths)
