"""Freeze the MQ165 comparison and label-free decoding pilot.

python -B scripts/mq165_lock.py RUNS TEACHER NEW_FOLDER
Read sealed training responses. Save per-row decisions locally, export counts only.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_policy import sign, require
from mq77_inputs import seal, load, MODELS
from mq150_data import same
import mq165_inputs as source
import mq165_stats as stats

REPORT = Path(__file__).resolve().parents[1]/"reports/mq165_coupling"
CHECK = {"mirror": [(10, 23, 16), (12, 28, 21)], "transfer": [(28, 106, 188), (28, 108, 192)]}


def signature():
    paths = [Path(x) for x in (source.__file__, stats.__file__, __file__)]
    paths += [REPORT/"protocol.md", REPORT.parent/"mq164_replace/next.md"]
    return {p.name: digest(p) for p in paths}


def variants(z):
    action = sign(z["T"])*z["h"]
    for key, a in (("matched", None), ("fix_alpha", z["a"])):
        yield key, stats.blocks(z["topic"], z["h"], action, a)


def pilot(votes, group, ix, masses):
    out = {}
    for name, x in votes.items():
        old = votes["M" if name == "alias" else "B"]
        diff = x != old
        require(diff.sum() == diff[ix].sum(), "fallback drift")
        out[name] = dict(changes=int(diff.sum()), groups=len(set(group[diff[ix]])),
                         missing=int(sum(x == 0)), positive=int(sum(x[ix] == 1)))
    gap = np.stack([masses["E"], masses["X"]])
    return dict(decisions=out, word_minus_color=dict(reads=gap.size, above=int(sum(gap.ravel() > 0)),
                quantiles=np.percentile(gap, [5, 50, 95]).tolist()))


def complete(state, direct, margins):
    """Extend anatomical predictions to all rows. They already include h."""
    dual = state == 3
    require(state.shape == direct.shape and np.isin(direct, [-1, 0, 1]).all(), "fallback")
    out = {}
    for k, v in margins.items():
        require(v.shape == (int(dual.sum()),), "dual votes")
        ans = np.where(abs(state) == 1, state, direct)
        ans[dual] = sign(v)
        out[k] = ans
    return out


def lock(root, teacher, out):
    code = signature()
    out.mkdir()
    table = {}
    for p, m, ref, z in source.bind(root, teacher):
        g, repeats, margins, masses = stats.signals(z, z["h"], z["a"])
        votes = complete(z["state"], ref["direct"], margins)
        for k, name in (("B", "P"), ("M", "M"), ("E", "E"), ("N", "N")):
            same(votes[k], ref[name])
        z.update(T=g[:, 2], primary=g)
        groups = {k: stats.coverage(cells, z["source"], z["cluster"]) for k, cells in variants(z)}
        basic = groups["matched"]
        same([basic[k] for k in ("cells", "rows", "pairs")], CHECK[p][MODELS.index(m)])
        detail = pilot(votes, z["topic"], z["ix"], masses)
        info = dict(n=len(z["state"]), dual=len(g), topics=len(set(z["topic"])),
                    pilot=detail, **groups)
        table.setdefault(p, {})[m] = info
        np.savez(out/(p+"_"+m+".npz"), **z)
        np.savez(out/(p+"_"+m+"_votes.npz"), **votes)
        print(p, m, basic, "new decisions", detail["decisions"]["plus"])
    require(len(list(out.iterdir())) == 8 and code == signature(), "snapshot")
    dump(out/"coverage.json", table)
    dump(out/"seal.json", dict(code=code, files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


def frozen(folder, pin):
    meta = seal(folder, pin)
    require(meta["code"] == signature() and len(meta["files"]) == 9, "unstable analysis")
    return load(folder/"coverage.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=3, type=Path)
    lock(*parser.parse_args().paths)
