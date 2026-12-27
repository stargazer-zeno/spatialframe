"""Two-input actions for MQ78. Called by mq78_predict with no target answers.

Margins are positive toward the screen-right candidate in both color orders.
h/g convert screen order to body order. j refers to initial screen palette.
"""
import numpy as np

from mq77_policy import require, sign

POLICIES = ("B", "V", "X0", "X1", "P")


def decide(a, b, h, g, changed, direct, single):
    n = len(h)
    require(all(t.shape == (n, 2) and np.isfinite(t).all() for t in (a, b, direct)),
            "score dimensions")
    require(all(t.shape == (n,) and np.isin(t, [-1, 0, 1]).all() for t in (h, g, single))
            and not np.any(h*single), "side map")
    require(changed.shape == (n,) and changed.dtype == bool and
            not np.any(changed & (h*g == 0)), "alternative availability")
    base = a*h[:, None]
    fallback = np.where(single != 0, single, sign(direct.mean(1)))
    baseline = np.where(h != 0, sign(base.mean(1)), fallback)
    alt = b*g[:, None]
    # For opposite estimated permutations the same screen palette already
    # exchanges the colors assigned to each anatomical side.
    output = {"B": baseline, "V": np.where(changed, sign(alt.mean(1)), baseline)}
    for j in (0, 1):
        k = np.where(h == g, 1-j, j)
        mixed = (base[:, j]+alt[np.arange(n), k])/2
        output["X"+str(j)] = np.where(changed, sign(mixed), baseline)
    output["P"] = np.where(changed, sign((base+alt).mean(1)/2), baseline)
    return {**output, "h": h, "g": g, "changed": changed, "single": single,
            "calls": 2*(single == 0), "a": a, "b": b, "direct": direct}
