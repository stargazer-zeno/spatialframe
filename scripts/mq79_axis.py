"""MQ79 frozen fusion rules and label-free bounds, called by mq79_predict.

Directions and the two candidates use screen order. A value of zero withholds
a tool answer. Identity is applied only after ranking.
"""
import numpy as np
from mq77_policy import require, sign


def visual(logits):
    """Compute order-corrected margins toward image right in each view."""
    x = np.asarray(logits, dtype=float)
    require(x.shape == (2, 4, 2) and np.isfinite(x).all(), "two views, four requests")
    diff = x[:, :, 1] - x[:, :, 0]
    return (diff[:, ::2] - diff[:, 1::2])/2


def distance(maps, centers):
    """Signed preference for the screen-right candidate being nearer."""
    require(maps.ndim == 3 and maps.shape[0] == 2 and np.isfinite(maps).all(), "two maps")
    _, h, w = maps.shape
    r = max(1, round(.01*min(w, h)))
    require(len(centers) == 2 and centers[0][0] < centers[1][0], "candidate order")
    def med(z, p):
        x, y = p
        require(0 <= x < w and 0 <= y < h, "center outside")
        x, y = min(w-1, round(x)), min(h-1, round(y))
        return float(np.median(z[max(0,y-r):y+r+1, max(0,x-r):x+r+1]))
    return [med(a, centers[1])-med(a, centers[0]) for a in (maps[0], maps[1, :, ::-1])]


def stable(a, b):
    v = sign(a)
    return np.where(v == sign(b), v, 0)


def decide(view, camera, vertical, head, axis, polarity, h):
    n = len(axis)
    require(view.shape == (n, 2, 2) and camera.shape == (n, 2)
            and all(x.shape == (n,) for x in (head, vertical, h, polarity, axis)), "shape")
    require(np.isin(h, [-1, 1]).all() and np.isin(axis, [0, 1, 2]).all()
            and np.isin(polarity, [-1, 0, 1]).all() and np.isin(head, [-1, 0, 1]).all()
            and np.array_equal(axis == 0, polarity == 0), "selection")
    H, T = stable(view[:, 0], -view[:, 1]).T
    C = stable(*camera.T)
    live = (axis != 0) & (H != 0) & (T != 0)
    right = np.ones(n, dtype=int)
    pick = dict(semantic=np.where(axis == 1, H, T), swapped=np.where(axis == 1, T, H),
                H=H, T=T, C=C, right=right, left=-right, low=sign(vertical), head=head)
    # Each policy is an intervention on exactly the same semantic support.
    action = {k: np.where(live, v*polarity*h, 0) for k, v in pick.items()}
    return dict(**action, live=live, dual=(H*T != 0), three=live & (C != 0),
                reverse=live & (H != T), Hraw=H, Traw=T, Craw=C, axis=axis, h=h,
                polarity=polarity, camera=camera, visual=view, headraw=head, vertical=vertical)


def bounds(axis, reverse):
    """Optimistic, label-free gains, measured in numbers of correct answers."""
    require(reverse.dtype == bool and not np.any(reverse & (axis == 0)), "reverse support")
    a, b = [int((reverse & (axis == k)).sum()) for k in (1, 2)]
    return dict(any_route=(a+b)//2, semantic=min(a, b))


def audit(d, groups, category):
    axis = d["axis"]
    live = d["live"]
    three = d["three"]
    H, T, C = [d[k+"raw"] for k in ("H", "T", "C")]
    one, keep = d["one"], ~d["frequent"]
    rev = d["reverse"]
    def analyze(mask):
        counts = {}
        def add(k, m):
            counts[k] = dict(n=int((mask & m).sum()), groups=len(set(groups[mask & m])))
        add("all", mask)
        add("requested", axis != 0)
        add("live", live)
        add("three", three)
        add("reverse", rev)
        add("reverse_H", rev & (axis == 1))
        add("reverse_T", rev & (axis == 2))
        add("H_only", three & (H != T) & (T == C))
        add("T_only", three & (T != H) & (H == C))
        add("C_only", three & (C != H) & (H == T))
        add("all_same", three & (C == H) & (H == T))
        add("H_seen", H != 0)
        add("T_seen", T != 0)
        add("C_seen", C != 0)
        add("head_seen", d["headraw"] != 0)
        add("H_T_disagree", (H*T == -1))
        return dict(counts=counts, upper=bounds(axis, rev & mask))
    masks = dict(all=np.ones(len(live), bool), person_only=one, rare=keep,
                 H=(axis == 1), T=(axis == 2), **{k: category == k for k in np.unique(category)})
    data = {k: analyze(v) for k, v in masks.items()}
    gate = all(data[t]["counts"][k]["groups"] >= m
               for t, m in [("all", 3), ("person_only", 1)] for k in ("reverse_H", "reverse_T"))
    return dict(rows=data, gate=gate)
