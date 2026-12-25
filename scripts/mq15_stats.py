"""Paired MQ15 statistics. Import summarize from the seal-aware score reader.

scores maps each mode to [N,4] logits in *original letter order*, including
rotations and reversed roles. Process Around or one video stratum at a time.
All estimates with source weighting use a mean of within-source means.
JSON rates are fractions except *_pp. No data access or fitting here.
"""
from collections import defaultdict
import re

import numpy as np


SEED = 20261226
DRAWS = 10000
_COMMON = {"full", "text", "options", "wrong", "first", "roll", "repeat", "shuffle"}
_REQUIRED = {"around": _COMMON | {"query", "template"},
             "video": _COMMON | {"bbox", "dense", "swap"}}
_RULES = ("fewest_segments", "most_segments", "shortest", "longest")
_FIXED = tuple("fixed_" + letter for letter in "ABCD")


class _Sources:
    def __init__(self, source):
        _, self.index, self.sizes = np.unique(source, return_inverse=True, return_counts=True)
        self.k = len(self.sizes)
        self.draw = np.random.default_rng(SEED).integers(self.k, size=(DRAWS, self.k))

    def means(self, values):
        return np.bincount(self.index, weights=values) / self.sizes

    def interval(self, by_source):
        sample = by_source[self.draw].mean(1)
        return np.percentile(sample, [2.5, 97.5]).tolist()

    def difference(self, a, b):
        # All terms share the same questions and sampled source IDs.
        delta = self.means(a.astype(float) - b)
        ci = self.interval(delta)
        avg = float(delta.mean())
        out = dict(mean=avg, ci=ci, delta_pp=100*avg, ci_pp=[100*x for x in ci],
                   wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                   losses=int((delta < 0).sum()))
        if np.ndim(b):  # uniform guessing uses its exact expectation
            out.update(only_a=int((a & ~b).sum()), only_b=int((~a & b).sum()),
                       both=int((a & b).sum()), neither=int((~a & ~b).sum()))
        return out


def _decision(z):
    unique = (z == z.max(axis=1, keepdims=True)).sum(axis=1) == 1
    return np.where(unique, z.argmax(1), -1)


def _predictions(task, scores, options):
    n = len(options)
    if not _REQUIRED[task].issubset(scores):
        raise ValueError(f"missing {task} arms: {sorted(_REQUIRED[task] - scores.keys())}")
    reserved = {"uniform", "full_roll", "full_repeat", "full_swap", *_FIXED, *_RULES}
    if reserved.intersection(scores):
        raise ValueError("input name collides with derived arm")
    logits = {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()}
    if any(v.shape != (n, 4) or not np.isfinite(v).all() for v in logits.values()):
        raise ValueError("expected finite [N,4] aligned logits")
    modes = ["roll", "repeat"] + (["swap"] if task == "video" else [])
    for name in modes:
        logits["full_" + name] = .5*logits["full"] + .5*logits[name]
    pred = {k: _decision(z) for k, z in logits.items()}
    pred.update({k: np.full(n, j) for j, k in enumerate(_FIXED)})
    if task == "video":
        segments = np.array([[len(re.findall(r"\(\d+\)", t)) for t in row] for row in options])
        lengths = np.array([[len(t.strip()) for t in row] for row in options])
        # Heuristics use the first extremum in the native A to D order.
        pred.update(fewest_segments=segments.argmin(1), most_segments=segments.argmax(1),
                    shortest=lengths.argmin(1), longest=lengths.argmax(1))
    return pred


def _arm(p, hit, sources):
    z = sources.means(hit)
    return dict(n=len(hit), correct=int(hit.sum()), unresolved=int((p<0).sum()),
                acc=float(hit.mean()), source_acc=float(z.mean()), ci=sources.interval(z),
                letters=np.bincount(p[p>=0], minlength=4).tolist())


def _consistency(a, b, y):
    valid = (a >= 0) & (b >= 0)
    return dict(n=len(y), same=int((valid & (a == b)).sum()),
                changed=int((valid & (a != b)).sum()), both_valid=int(valid.sum()),
                both=int(((a == y) & (b == y)).sum()))


def _donor_links(public, sources, full, wrong):
    """Descriptive sensitivity. Join the sources connected by any borrowed view."""
    root = np.arange(sources.k)
    for i, row in enumerate(public):
        d = row.get("donor")
        if not isinstance(d, (int, np.integer)) or not 0 <= d < len(public):
            return dict(available=False)
        a, b = sources.index[[i, d]]
        root[root == root[b]] = root[a]
    _, idx, sizes = np.unique(root, return_inverse=True, return_counts=True)
    z = sources.means(full.astype(float) - wrong)
    out = dict(available=True, components=len(sizes), sizes=sizes.tolist(),
               mean=float(z.mean()), ci=None)
    if len(sizes) >= 2:
        # Sample whole components but retain equal source weighting.
        totals = np.bincount(idx, weights=z)
        draw = np.random.default_rng(SEED).integers(len(sizes), size=(DRAWS, len(sizes)))
        ratios = totals[draw].sum(1) / sizes[draw].sum(1)
        out["ci"] = np.percentile(ratios, [2.5, 97.5]).tolist()
    return out


def _around(pred, labels, public, source, options, y):
    """Compare answers by option meaning within each native turn pair."""
    rows = defaultdict(dict)
    order = []
    views = []
    for i, (label, job, opts) in enumerate(zip(labels, public, options)):
        turn = label["turn"]
        pair = rows[(source[i], label["pair"])]
        if turn not in ("left", "right") or turn in pair:
            raise ValueError("expected one row per turn")
        pair[turn] = i
        query = re.search(r"as shown in image ([123])\b", job["question"])
        views.append(int(query[1]) if query else job["query"] + 1)
        cleaned = tuple(t.strip().casefold().rstrip(".") for t in opts)
        if len(set(cleaned)) != 4:
            raise ValueError("duplicate semantic option")
        order.append(cleaned)
    if any(len(pair) != 2 for pair in rows.values()):
        raise ValueError("missing matched turn")
    left, right = np.array([[r["left"], r["right"]] for r in rows.values()]).T
    for a, b in zip(left, right):
        if views[a] != views[b] or sorted(order[a]) != sorted(order[b]):
            raise ValueError("different query view or option set in pair")

    # IDs are meaningful only inside a matched pair.
    semantic = np.array([[sorted(row).index(t) for t in row] for row in order])
    def encode(p):
        return np.where(p<0, -1, semantic[np.arange(len(y)),p])

    target = encode(y)
    change = target[left] != target[right]
    pair_report = {k: {} for k in pred}
    for kind, mask in (("all", np.ones(len(left), dtype=bool)), ("change", change), ("hold", ~change)):
        a, b = left[mask], right[mask]
        src = _Sources(source[a]) if len(a) else None
        for key, p in pred.items():
            obj = encode(p)
            valid = (p[a] >= 0) & (p[b] >= 0)
            changed = valid & (obj[a] != obj[b])
            correct = (p[a] == y[a]) & (p[b] == y[b])
            matched = valid & (changed == change[mask])
            z = src.means(correct) if src else None
            pair_report[key][kind] = dict(
                n=len(a), sources=src.k if src else 0, both=int(correct.sum()),
                left=int((p[a] == y[a]).sum()), right=int((p[b] == y[b]).sum()),
                both_valid=int(valid.sum()), same=int((valid & ~changed).sum()),
                changed=int(changed.sum()), same_letter=int((valid & (p[a] == p[b])).sum()),
                correct_pattern=int(matched.sum()), pattern_only=int((matched & ~correct).sum()),
                source_acc=float(z.mean()) if src else None, ci=src.interval(z) if src else None)
    def subsets(names):
        index = np.asarray(names)
        result = {}
        for name in np.unique(index):
            mask = index == name
            src = _Sources(source[mask])
            result[str(name)] = {k: _arm(p[mask], p[mask] == y[mask], src) for k,p in pred.items()}
        return result

    return dict(pairs=pair_report, turn=subsets([r["turn"] for r in labels]),
                query_view=subsets(views))


def _gate(task, split, full_vs, method_vs):
    visual = all(full_vs[name]["ci"][0] > 0 for name in ("text","wrong"))
    out = dict(visual=visual, method=None, strongest=[], minimum_gain_pp=None)
    if task == "video":
        smallest = min(v["mean"] for v in method_vs.values())
        positive = all(v["ci"][0] > 0 for v in method_vs.values())
        out.update(method=positive and (split == "hold" or smallest >= .05),
                   strongest=sorted(k for k,v in method_vs.items() if v["mean"] == smallest),
                   minimum_gain_pp=100*smallest)
    return out


def summarize(task, scores, labels, public, split):
    """Return JSON-native counts, paired effects and gates for one model.

    Each public row has four options in original letter order and a donor
    index. Each label row has a zero-based gold letter and source. Around
    requires matched pair IDs and turns. Video strata must be separate.
    """
    if task not in _REQUIRED or split not in ("dev", "hold"):
        raise ValueError("unknown task or split")
    if not labels or len(labels) != len(public):
        raise ValueError("empty or mismatched rows")
    y = np.asarray([r["gold"] for r in labels])
    if y.shape != (len(public),) or y.dtype.kind not in "iu" or not ((0<=y)&(y<4)).all():
        raise ValueError("expected original letters encoded as integers 0..3")
    options = [row["options"] for row in public]
    if any(not isinstance(row,(tuple,list)) or len(row)!=4 or
           not all(isinstance(t,str) and t.strip() for t in row) for row in options):
        raise ValueError("expected four nonempty option strings")
    source = np.asarray([r["source"] for r in labels])
    src = _Sources(source)
    pred = _predictions(task, scores, options)
    hit = {k:p==y for k,p in pred.items()}
    arms = {k:_arm(p,hit[k],src) for k,p in pred.items()}
    consistency = {k:_consistency(pred["full"],p,y) for k,p in pred.items() if k!="full"}

    def contrasts(ref):
        result = {k:src.difference(hit[ref],v) for k,v in hit.items() if k!=ref}
        result["uniform"] = src.difference(hit[ref],.25)
        return result

    full_vs = contrasts("full")
    method_vs = contrasts("full_swap") if task=="video" else {}
    out = dict(n=len(y), sources=src.k, source_sizes=src.sizes.tolist(), seed=SEED,
               draws=DRAWS, uniform=.25, arms=arms, consistency=consistency,
               full_vs=full_vs, method_vs=method_vs,
               gate=_gate(task,split,full_vs,method_vs),
               donor_links=_donor_links(public,src,hit["full"],hit["wrong"]))
    if task == "around":
        out.update(_around(pred,labels,public,source,options,y))
    return out
