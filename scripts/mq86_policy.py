"""Blind crossed-view decision rules. Called by mq86_decode before scoring."""
import numpy as np
from mq77_policy import require, sign
from mq85_policy import deploy


def decide(z, state, h, direct):
    """z maps each arm to two color margins, each positive for the second slot."""
    size = (len(h), 2)
    require(set(z) == {"C0", "C1", "G0", "G1", "D0", "D1", "O"} and
            all(x.shape == size and np.isfinite(x).all() for x in z.values()), "order grid")
    result = {}
    means = {"O": z["O"].mean(1)}
    result["O_raw"] = z["O"]
    for arm in ("C", "G", "D"):
        dual = np.stack([z[arm+slot] for slot in "01"], axis=1)
        if arm == "D":
            # The two views repeat different hands. Their slot choices have no labels.
            result["D_raw"] = dual
            continue
        dual[:, 1] *= -1
        result[arm+"_raw"] = dual
        result[arm+"_separate"] = sign(dual.mean(2))
        means[arm] = dual.mean((1, 2))
    return dict(result, **deploy(state, h, direct, means))
