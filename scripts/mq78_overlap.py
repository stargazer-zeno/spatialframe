"""Post-hoc intersection of MQ78 errors and MQ72 question geometry programs.

python -B scripts/mq78_overlap.py MQ72 ROOT NEW_JSON
No fitting. Keep the original B fallback on rows with no program.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq61_score import array
from mq77_inputs import MODELS, seal, load
from mq77_policy import require
from mq78_agent import POLICIES
from mq78_score import transition

OBS = "aadc26a9347f6f8c55cc771f112660a6c41a24eeec3c130ca0b2707503ba78f7"
PRE = "a9d1bc9c543169bbaa098568799241eea782666e52151748b96e5b5a977ca756"


def partition(d):
    masks = dict(changed=d["changed"], fixed=(d["h"] != 0) & ~d["changed"],
                 single=d["single"] != 0, direct=(d["single"] == 0) & (d["h"] == 0))
    require((sum(masks.values()) == 1).all(), "row partition")
    return masks


def compare_rules(block, answer, y, shared, group):
    eligible = block & (answer != 0)
    covered = eligible & shared
    right = covered & (answer == y)
    return dict(n=int(block.sum()), available=int(eligible.sum()), common=int((block & shared).sum()),
                common_covered=int(covered.sum()), common_fixed=int(right.sum()),
                fixed_groups=len(set(group[right])))


def run(previous, root, out):
    obs, pred = previous/"observe", previous/"predictions"
    seal(obs, OBS)
    seal(pred, PRE)
    bank = array(obs/"bank.npz")
    pr = array(pred/"programs.npz")
    t = array(root/"results/targets.npz")
    ref = load(root/"results/summary.json")
    y, group, part = [t[k] for k in ("y", "group", "part")]
    require(len(y) == 609 and len(set(group)) == 484, "training population")
    for k in ("group", "part"):
        np.testing.assert_array_equal(bank[k], t[k])
    new, old = {}, {}
    for key in MODELS:
        new[key] = array(root/"predictions"/(key+"_mirror.npz"))
        old[key] = array(pred/(key+".npz"))
        np.testing.assert_array_equal(new[key]["h"], bank["h"])
        np.testing.assert_array_equal(new[key]["B"], old[key]["F"])
    shared = np.logical_and.reduce([a[k] != y for a in new.values() for k in POLICIES])
    require(shared.sum() == ref["mirror"]["all"]["all_five_wrong"], "shared errors")
    groups = dict(all=np.ones(len(y), bool), **{k: part == k for k in ("hand", "foot", "leg")})
    bins = partition(new["q4"])
    disjoint = {}
    for name, rows in groups.items():
        disjoint[name] = {}
        for tag, selected in bins.items():
            use = rows & selected
            disjoint[name][tag] = [int(use.sum()), int((use & shared).sum())]
        require(sum(x[1] for x in disjoint[name].values()) == ref["mirror"][name]["all_five_wrong"],
                "part counts")
    results = {}
    for k in ("P", "M"):
        action = pr[k]*bank["h"]
        require(np.array_equal(action != 0, pr[k] != 0), "absent identity")
        scope = {tag: compare_rules(mask, action, y, shared, group)
                 for tag, mask in {**groups, **bins}.items()}
        codes = {str(code): compare_rules(pr["code"] == code, action, y, shared, group)
                 for code in np.unique(pr["code"])}
        effects = {}
        for key in MODELS:
            f = new[key]["B"]
            merged = np.where(action != 0, action, f)
            check = np.where(action != 0, action, old[key]["R"])
            np.testing.assert_array_equal(check, old[key][k])
            effects[key] = {tag: transition(f, merged, y, group, subset)
                            for tag, subset in groups.items()}
            effects[key]["original_mq72_correct"] = int((check == y).sum())
        results[k] = dict(scope=scope, programs=codes, effects=effects)
        print(k, scope["all"], [(key, d["all"]["gain"], d["all"]["harm"],
                              d["original_mq72_correct"]) for key, d in effects.items()])
    dump(out, dict(groups=len(set(group)), shared_groups=len(set(group[shared])),
                   counts_n_and_common=disjoint, rules=results))
    print(disjoint)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "root", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
