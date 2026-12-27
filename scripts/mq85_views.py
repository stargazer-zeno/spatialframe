"""MQ85 interventions used by capture and decoding. No images or QA labels are added."""
from pathlib import Path
from hashlib import sha256

from mq8_data import read
from mq57_capture import SUFFIX
from mq77_policy import require
from mq77_inputs import seal
from mq84_views import requests, SIZES

PLAN = "62b8a68d0c3c862f8a5e159c0203191b44c8a6dd26f28aba5e0708ece2510edd"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq85_rename/protocol.md"
PREVIOUS = "dca91e43e2a889d8b2aed704c97439d8bde128bedfc410e092034585893ad8d2"
PILOT = (0, 1, 2, 3, 4, 5, 4+SIZES[0], 5+SIZES[0])
ARMS = ("N", "R", "U", "V")


def rotation(i):
    j = i % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def history(root, key):
    from mq77_inputs import load
    seal(root/"blind", PREVIOUS)
    old = Path((root/"capture.path").read_text().strip())/key
    seal(old, load(root/"blind/cost.json")[key]["seal"])
    records = read(old/"pilot.jsonl")+read(old/"scores.jsonl")
    require(len(records) == 4+sum(SIZES) and all(r["index"] == i for i, r in enumerate(records)),
            "capture order")
    return records


def texts(base, neutral):
    """At a given swap only the text changes. R uses the other N prompt verbatim."""
    require(base.endswith(SUFFIX) and len(neutral) == 2, "prompt")
    prefix = base[:-len(SUFFIX)]+"\n"

    def attach(a, b):
        return prefix+f"{a} marks the person's own hand. {b} marks the person's own hand."+SUFFIX

    descriptors = [prefix+f"Red marks the person's {a} hand. Blue marks the person's {b} hand."+SUFFIX
                   for a, b in (("alpha", "beta"), ("beta", "alpha"))]
    require(set(neutral) == set(descriptors), "names")
    # Red is at screen-left for swap=0, screen-right for swap=1.
    alpha = -1 if neutral[0] == descriptors[0] else 1
    return dict(N=list(neutral), R=list(reversed(neutral)),
                U=[attach("Red", "Blue")]*2, V=[attach("Blue", "Red")]*2), alpha


def render(row):
    old, stamps = requests(row)
    require(stamps == row["stamps"], "rendering or prior text")
    prompts, alpha = texts(old["L"][0][1], [t for _, t in old["N"]])
    jobs = {k: [(im, prompts[k][i]) for i, (im, _) in enumerate(old["N"])] for k in ARMS}
    ids = {k: [sha256(t.encode()).hexdigest() for _, t in jobs[k]] for k in ARMS}
    require(len({(i, t) for a in ARMS for i, t in enumerate(ids[a])}) == 8, "distinct inputs")
    return jobs, ids, alpha
