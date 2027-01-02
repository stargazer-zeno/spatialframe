"""MQ175 review allocations and cost rules. Used by mq175_lock before scoring.

Rows index questions, rounds and answer models, in that order. An index
selects the exact existing input and response, including any abstention.
"""
from hashlib import sha256
from itertools import combinations
import numpy as np
from mq77_policy import require

SOURCES = ("Full", "D", "L", "X")
MODELS = ("q4", "q8", "iv")
PAIRS = tuple(combinations(range(3), 2))
SEED = 20270102
COST = ("q4_inputs", "q4_tokens", "q8_inputs", "q8_tokens", "iv_inputs",
        "iv_tokens", "iv_tiles", "iv_encoded", "frame_poses", "depth_views",
        "detection_images", "detection_categories", "crop_poses")


def majority(v):
    """At least two actual votes for a side. One vote and two ties abstain."""
    require(v.shape[-1] == 3 and np.isin(v, [-1, 0, 1]).all(), "votes")
    return ((v == 1).sum(-1) >= 2).astype(int) - ((v == -1).sum(-1) >= 2)


def phase(key):
    return int.from_bytes(sha256(f"{SEED}/{key}".encode()).digest()[:8], "big") % 3


def rotations(active, start, k):
    require(k in (1, 2) and active.dtype == bool and active.shape == start.shape and
            active.ndim == 1 and np.isin(start, [0, 1, 2]).all(), "rotation")
    slot = (np.arange(3)[None, :, None] - start[:, None, None]) % 3
    m = np.arange(3)[None, None, :]
    sync = active[:, None, None] & np.broadcast_to(slot < k, (len(start), 3, 3))
    stagger = active[:, None, None] & ((slot - m) % 3 < k)
    return sync, stagger


def cross(active, mark):
    """DD + MM versus DM + MD for each of three reviewer pairs."""
    require(mark in (2, 3), "marker code")
    a = np.zeros((len(active), 6, 3), dtype=np.int8)
    b = a.copy()
    for j, (u, v) in enumerate(PAIRS):
        for t, (one, two) in enumerate(((1, mark), (mark, 1))):
            i = 2*j + t
            a[active, i, u] = b[active, i, u] = a[active, i, v] = one
            b[active, i, v] = two
    return a, b


def designs(active, keys):
    """Build all comparisons from metadata only. Zero always keeps Full."""
    start = np.array([phase(k) for k in keys])
    one = np.zeros((len(active), 1, 3), dtype=np.int8)
    out = {"Full": one}
    for code, name in enumerate(SOURCES[1:], 1):
        out["raw_"+name] = np.full_like(one, code)
        out[name+"_all"] = active[:, None, None]*code + one
        for k in (1, 2):
            same, other = rotations(active, start, k)
            out[name+"_sync"+str(k)] = same*code
            out[name+"_stagger"+str(k)] = other*code
            for pair in combinations(range(3), k):
                s = one.copy()
                for j in pair:
                    s[active, 0, j] = code
                out[name+"_"+"".join(map(str, pair))] = s
        if code != 1:
            out[name+"_same"], out[name+"_mixed"] = cross(active, code)
    return {k: v.astype(np.int8) for k, v in out.items()}


def comparisons():
    for key in SOURCES[1:]:
        for k in ("1", "2"):
            yield key+"_stagger"+k, key+"_sync"+k
        if key != "D":
            yield key+"_mixed", key+"_same"


def materialize(votes, price, picks, original=False):
    """Index whole two-order calls. Historical baselines have their own tools."""
    n, r, m = picks.shape
    require(m == 3 and votes.shape == (n, 4, 3) and price.shape == (n, 4, 11)
            and np.isin(picks, np.arange(4)).all(), "call shape")
    rows = np.arange(n)[:, None, None]
    answer = votes[rows, picks, np.arange(3)]
    c = price[rows, picks]
    if original:
        require((picks == picks[0, 0, 0]).all(), "historical baseline")
    base = int(picks[0, 0, 0]) if original else 0
    extra = np.broadcast_to(price[:, None, base, 6:], (n, r, 5))
    fees = np.concatenate((c[:, :, 0, [0, 1]], c[:, :, 1, [0, 2]],
                           c[:, :, 2, [0, 3, 4, 5]], extra), axis=-1)
    return answer, fees


def early(picks, answer, full, active, fees):
    """Account only for a second call whose result cannot change the majority."""
    use = picks != 0
    require((use.sum(-1) == 2*active[:, None]).all(), "two reviews")
    first = use.argmax(-1)
    second = 2 - use[:, :, ::-1].argmax(-1)
    initial = np.take_along_axis(answer, first[..., None], -1)[..., 0]
    stop = active[:, None] & (initial == full[:, :1])
    skip = stop[..., None] & (second[..., None] == np.arange(3))
    decided = majority(np.where(skip, 0, answer))
    require(np.array_equal(decided, majority(answer)), "early majority changed")
    saved = np.zeros_like(fees)
    for j, (a, b) in enumerate(((0, 2), (2, 4), (4, 8))):
        saved[:, :, a:b] = fees[:, :, a:b]*skip[:, :, j, None]
    return skip, saved
