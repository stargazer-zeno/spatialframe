"""Post hoc shortcut checks. No new model runs and no changes to the primary screen.

Run mq12_controls.py MQ9 RUN MINDCUBE NEW_JSON from root. Read only the two
GigaHands development slices, sealed logits and original MindCube training rows.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump
from mq12_inventory import parse
from mq12_frame import CLASSES, REVISIONS


def view_index(path):
    """Can indices alone predict whether the two simultaneous edits cancel?"""
    tables = defaultdict(dict)
    data = (path/"raw/MindCube_train.jsonl").read_bytes()
    for line in data.splitlines():
        r = parse(json.loads(line))
        if r and len(set(r[0][-1])) == 4:
            group, v, s, a = r
            assert (v, s) not in tables[group]
            tables[group][v, s] = a
    counts = Counter()
    for table in tables.values():
        vs = [v for v in range(1,5) if all((v,s) in table for s in ("left","right"))]
        for v,w in combinations(vs,2):
            for s,t in (("left","right"), ("right","left")):
                same = table[v,s] == table[w,t]
                counts[("opposite" if w-v == 2 else "adjacent") + ("_same" if same else "_changed")] += 1
    return {k:counts[k] for k in ("opposite_same","opposite_changed","adjacent_same","adjacent_changed")}


def compare(m0, m1, left):
    """The joint decision assumes one left and one right hand, unlike independent QA."""
    assert left in (0, 1) and np.isfinite([m0, m1]).all()
    if left:
        m0, m1 = m1, m0
    return dict(joint_correct=bool(m0 < m1), tied=bool(m0 == m1),
                strict=bool(m0 < 0 < m1), same_answer=bool(m0*m1 > 0))


def paired(views, run, model, main):
    out = run/"gpu"/model
    assert digest(out/"config.json") == json.loads((out/"seal.json").read_bytes())["files"]["config.json"]
    cfg = json.loads((out/"config.json").read_bytes())
    assert cfg["labels"] == CLASSES and cfg["jobs"] == digest(run/"plan/jobs.jsonl")
    jobs = checked(run/"plan", "jobs.jsonl", "seal.json")
    logits = checked(out, "logits.jsonl", "seal.json")
    assert len(jobs) == len(logits) == 1904
    margins = {}
    for i, (j, r) in enumerate(zip(jobs, logits)):
        assert i == r["index"]
        key = j["id"],j["bg"],j["frame"],j["target"]
        s = np.asarray(r["scores"], dtype=float)
        z = np.exp(s - s.max())
        assert key not in margins and len(z) == 4
        margins[key] = np.log(z[2:].sum()) - np.log(z[:2].sum())
    result = {}
    for group in ("fixed","pilot"):
        truth = checked(views/group,"sides.jsonl","labels.seal.json")
        for bg in (["photo","gray"] if group == "fixed" else ["photo"]):
            for q in ("body","image"):
                cnt = Counter()
                for r in truth:
                    left = r["left"] if q == "body" else 0
                    a,b = (margins[r["id"],bg,q,i] for i in (0,1))
                    cnt.update(compare(a,b,left))
                ref = main[group][bg]["total"][q]
                assert cnt["strict"] == ref["both"] and cnt["same_answer"] == ref["constant"]
                result[f"{group}_{bg}_{q}"] = dict(cnt,n=len(truth))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("views", "run", "mindcube", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main = json.loads((a.run/"frames.json").read_bytes())["models"]
    result = {m:paired(a.views,a.run,m,main[m]) for m in REVISIONS}
    dump(a.out, dict(paired=result, index_rule=view_index(a.mindcube)))
