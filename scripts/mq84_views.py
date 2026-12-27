"""MQ84 pure prompt interventions and replay rendering. No QA supervision."""
from hashlib import sha256
from pathlib import Path

from mq33_inputs import image
from mq34_views import render
from mq57_capture import SUFFIX
from mq58_capture import inputs
from mq77_policy import require

PLAN = "32ea9737e5ea34fa629ffce856bb7485f0fa65ecf6050f864afe146f9506ccdf"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq84_timing/protocol.md"
ARMS = ("L", "E", "N", "X")
PANELS = ("transfer", "mirror")
SIZES = (128, 184)


def prompts(text, h, sha, swap):
    """Return all four texts. Red is at screen index swap. Slot zero is screen-left."""
    require(text.endswith(SUFFIX) and h in (-1, 1) and swap in (0, 1), "prompt")
    left = int(h == -1)
    neutral = sha256(("MQ84"+sha).encode()).digest()[-1] % 2

    def insert(slot, names):
        j = slot ^ swap
        line = f"Red marks the person's {names[j]} hand. Blue marks the person's {names[1-j]} hand."
        return text[:-len(SUFFIX)]+"\n"+line+SUFFIX

    return dict(L=text, E=insert(left, ("left", "right")),
                N=insert(neutral, ("alpha", "beta")), X=insert(1-left, ("left", "right")))


def requests(row):
    if row["panel"] == "mirror":
        im = image(row["im"])
        pairs = [(render(im, spec), spec[1]) for spec in row["specs"]]
        sha = row["im"]["sha"]
    else:
        pairs, _ = inputs(row["im"])
        sha = row["im"]["sha"]
    rgb = [sha256(v.tobytes()).hexdigest() for v, _ in pairs]
    require(len(set(rgb)) == 2 and pairs[0][1] == pairs[1][1], "two color images")
    result = {a: [] for a in ARMS}
    stamps = {a: [] for a in ARMS}
    for swap, (v, label) in enumerate(pairs):
        for a, text in prompts(label, row["h"], sha, swap).items():
            result[a].append((v, text))
            stamps[a].append([rgb[swap], sha256(text.encode()).hexdigest()])
    require(all(result["E"][s][1] == result["X"][1-s][1] for s in (0, 1)), "opposite prompt")
    return result, stamps


def rotation(i):
    offset = i % len(ARMS)
    return ARMS[offset:] + ARMS[:offset]
