"""Build current-question-only inputs and a separate same-fold content control.

python -B scripts/mq53_inputs.py BASE ARCHIVE MODELS MQ52_INPUT METER NEW
No answer access. Only summary.json is suitable for release.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan, components
from mq34_vlm import processor, settings
from mq51_grid import METER
from mq52_inputs import batch, norm
from mq52_pilot import INPUT


def prompts(q, other, dot):
    """Only W can depend on other. No token of q is removed or padded."""
    require(q and dot not in q[:1] and (other is None or 0 < len(other) <= len(q)), "question lengths")
    empty = [dot]*len(q)
    wrong = q if other is None else other+empty[len(other):]
    require(other is None or (wrong != q and wrong != empty), "degenerate mismatch")
    return [[q, empty], [empty, empty], [wrong, empty], [empty, q]]


def choose(i, bank, meta, groups):
    """Use only same-part/fold, distinct source and photo. Prefer native length."""
    a = bank[i]
    part, fold = meta[i]
    candidates = [j for j, b in bank.items() if meta[j] == (part, fold) and
                  groups[i] != groups[j] and a["photo"]["sha"] != b["photo"]["sha"] and
                  norm(a["question"]) != norm(b["question"]) and len(b["original"]) <= len(a["original"])]
    return min(candidates, key=lambda j: (-len(bank[j]["original"]), j), default=None)


def inputs(base, old, key):
    require(digest(old/"seal.json") == INPUT, "wrong historical capture")
    verify(old, load(old/"seal.json")["files"])
    rows = load(old/(key+".json"))
    public, idx, fold, part = plan(base)
    comp = components(public, idx)
    require(all(len(set(fold[comp == j])) == 1 for j in set(comp)), "split overlap")
    bank = {r["i"]: r for r in rows}
    require(len(bank) == len(rows) == 609, "question count")
    info = [(p, f) for p, f in zip(part, fold)]
    groups = [r["group"] for r in idx]
    out = []
    for i, row in bank.items():
        require(public[i]["sha"] == row["photo"]["sha"] and public[i]["question"] == row["question"]
                and row["part"] == part[i], "identity")
        j = choose(i, bank, info, groups)
        dot = row["prompts"][1][0][0]
        other = None if j is None else bank[j]["original"]
        kind = "missing" if other is None else "exact" if len(other) == len(row["original"]) else "padded"
        r = {k: v for k, v in row.items() if k not in ("prompts", "donor", "donor_size")}
        r.update(prompts=prompts(row["original"], other, dot), match=kind, donor=j, fold=int(fold[i]))
        out.append(r)
    return out


def run(base, archive, models, old, meter, out):
    import torch
    torch.set_num_threads(1)
    out.mkdir()
    require(digest(meter/"files.json") == METER, "wrong MQ47 meter")
    verify(meter, load(meter/"files.json"))
    result = {}
    for key in ("q4", "q8"):
        pro = processor(models, settings(archive, key))
        rows = inputs(base, old, key)
        historical = load(meter/(key+".json"))
        lengths = {r["i"]: r for group in historical.values() for r in group}
        for r in rows:
            enc = pro.tokenizer.encode
            require(enc(r["question"], add_special_tokens=False) == r["original"] and
                    enc(".", add_special_tokens=False) == r["prompts"][1][0][:1], "token drift")
            r["length"] = None
            if r["uv"]:
                data = batch(pro, r)
                r["length"] = data["input_ids"].shape[1]
                require(data["input_ids"].shape[0] == 4 and
                        int(data["mm_token_type_ids"][0].sum()) == lengths[r["i"]]["visual"], "grid drift")
        result[key] = {}
        for mode in ("smoke", "train"):
            use = [r for r in rows if mode == "train" or r["pilot"]]
            pairs = [r for r in use if r["uv"]]
            require((len(use), len(pairs)) == ((40, 14) if mode == "smoke" else (609, 435)), "sample size")
            fallback = sum(sum(lengths[r["i"]]["lengths"][:2]) for r in use if not r["uv"])
            cost = sum(r["length"] for r in pairs)
            result[key][mode] = dict(n=len(use), available=len(pairs), match=dict(Counter(
                r["match"] for r in pairs)), longest=max(r["length"] for r in pairs),
                contexts=4*len(pairs), diagnostic_tokens=4*cost, fallback_tokens=fallback,
                main_tokens=2*cost+fallback, cells=sum(lengths[r["i"]]["visual"] for r in pairs))
            print(key, mode, result[key][mode], flush=True)
        dump(out/(key+".json"), rows)
    dump(out/"summary.json", result)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), prior=INPUT, meter=METER,
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "models", "old", "meter", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
