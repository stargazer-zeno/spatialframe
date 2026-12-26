"""Run MQ32 from the project root using sealed MQ31/run and two public train directories.

python -B scripts/mq32_audit.py MQ31_RUN HAKE_DIR HALPE_DIR NEW
Writes only cue requests, anonymized statistics and seals. No model is run.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump
from mq32_mirror import audit, RUN, PINS
from mq32_hake import evaluate, load_data


def run(folder, hake, halpe, out):
    out.mkdir()
    mirror = audit(folder, out)
    dump(out/"mirror.json", mirror)
    data = load_data(hake, halpe)
    scores = {k: evaluate(data, offset) for k, offset in (("primary", 0), ("offset", 1))}
    dump(out/"external.json", scores)
    dump(out/"seal.json", dict(mq31=RUN, review=PINS, files={f.name: digest(f) for f in out.iterdir()},
                               code={p.name: digest(p) for p in Path(__file__).parent.glob("mq32*.py")},
                               protocol=digest(Path("reports/mq32_subject/protocol.md"))))
    print(mirror["routes"])
    for key, result in scores.items():
        print(key, result["supported"], result["flow"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "hake", "halpe", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
