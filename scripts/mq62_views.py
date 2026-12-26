"""Export only the 240 unmarked MirrorQA training requests.

python -B scripts/mq62_views.py BASE ARCHIVE PRIOR MQ61_INPUT NEW
Use MQ16, MQ8 and MQ37 for the first three paths. No fitted predictions or answers.
"""
import argparse
from pathlib import Path
from mq8_data import dump, digest
from mq16_fit import require, load
from mq16_features import prompt
from mq23_transfer import verify
from mq30_data import plan
from mq33_inputs import image
from mq39_inputs import rows
from mq61_score import array

SOURCE = "29f26b8ca7df7d1b15aaa065b8f53563e197e9c17f351e3113a2d6cdb02e80ff"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq62_privileged/protocol.md"


def build(base, archive, prior, folder):
    verify(folder, {"seal.json": SOURCE})
    verify(folder, load(folder/"seal.json")["files"])
    ids = array(folder/"target.npz")["ids"]
    public = plan(base)[0]
    jobs = []
    for i, (_, im, _, _) in zip(ids, rows(base, archive, prior, "full"), strict=True):
        r = public[i]
        require(im["name"] == r["name"] and im["sha"] == r["sha"], "image order")
        image(im)
        jobs.append(dict(im, texts=[prompt(r, k) for k in ("native", "swap")]))
    require(len(jobs) == len({j["sha"] for j in jobs}) == 240, "cohort")
    return jobs


def run(base, archive, prior, folder, out):
    jobs = build(base, archive, prior, folder)
    out.mkdir()
    dump(out/"jobs.json", jobs)
    dump(out/"seal.json", dict(jobs=digest(out/"jobs.json"), source=SOURCE,
                               protocol=digest(PROTOCOL), code=digest(Path(__file__))))
    print(len(jobs), "jobs", digest(out/"jobs.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "prior", "folder", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
