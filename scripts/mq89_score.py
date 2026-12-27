"""Score the preregistered annotation contrasts and strict four-query blocks.

python -B scripts/mq89_score.py MQ88 EXTRACT NEW_JSON
No trainable coefficients or SAM outputs enter this report.
"""
import argparse
import json
from pathlib import Path

from mq8_data import digest, dump
from mq75_data import require, SEED
from mq89_extract import PLAN, archive, recover
from mq89_geometry import HUMAN
from mq89_stats import answers, compare, counts, doubles, first, quartets, questions, strata


PIN_OLD = "be3b58fbf100d7bbeb4cbb7e014edbc66085416a31d92cd73b878b7c13df6e7f"
CONTRASTS = ("PB", "RB", "CR", "VC", "HV", "HB", "HP", "HC", "HR", "CP", "VP")


def reference(previous, data):
    rows, stages, pairs = archive(previous)
    obs = recover(data)
    require(set(obs) == set(stages["dual"]+stages["local"]), "observations")
    pred = {(i, j): answers(o, HUMAN) for i, rr in obs.items() for j, o in enumerate(rr)}
    for (i, j), a in pred.items():
        require(a["B"] == rows[i]["box"][j] and obs[i][j]["fallback"] == rows[i]["near"][j],
                "box prediction")
    path = previous/"shapes/predictions.json"
    require(digest(path) == PIN_OLD, "earlier prediction archive")
    old = json.loads(path.read_bytes())
    for pair in pairs:
        for i in pair:
            for j in (0, 1):
                for k in ("B", "H"):
                    require(old[str(i)]["B"+k][j] == pred[i, j][k], "frozen quartet")
    return rows, stages, pairs, obs, pred


def screen(main, clips, strict):
    def check(k):
        m = main["changes"][k]
        return dict(interval=m["ci"][0] > 0, folds=min(m["folds"]) > 0, omit=m["omit"][0] > 0,
                    first=clips["changes"][k]["net"] > 0, strict=strict["changes"][k]["net"] >= 0)
    return {"H-"+k: check("H-"+k) for k in "BPCV"}


def run(previous, data, out):
    rows, stages, pairs, obs, pred = reference(previous, data)
    ids, dual = stages["clean"], stages["dual"]
    strict = [i for p in pairs for i in p]
    def table(groups, **kwargs):
        return compare(rows, pred, groups, CONTRASTS, **kwargs)
    main = table(doubles(ids), boot=True)
    clips = table(doubles(first(rows, ids)))
    four = table(quartets(pairs), connected=True)
    flags = screen(main, clips, four)
    require(four["hits"]["B"] == 2 and four["hits"]["H"] == 20 and
            main["hits"]["B"] == 4933, "earlier counts")
    result = dict(plan=PLAN, seed=SEED, primary=main, first=clips, strict=four,
                  questions=table(questions(ids, rows)), strict_questions=table(questions(strict, rows)),
                  strict_frames=table(doubles(strict)),
                  original=table(doubles(dual)), original_questions=table(questions(dual, rows)),
                  flags=flags, evidence=all(all(v.values()) for v in flags.values()),
                  structure=counts(obs, ids), strict_structure=counts(obs, strict),
                  strata=strata(rows, obs, pred, ids, CONTRASTS),
                  strict_strata=strata(rows, obs, pred, strict, CONTRASTS))
    dump(out, result)
    print(out.resolve(), digest(out))
    for k in ("primary", "first", "strict", "questions", "strict_questions", "original"):
        print(k, result[k]["n"], result[k]["hits"])
    print(result["structure"], flags, result["evidence"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    run(*cli.parse_args().paths)
