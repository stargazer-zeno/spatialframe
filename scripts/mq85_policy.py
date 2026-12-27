"""MQ85 decision functions. Recombine a fixed two-color, two-name grid.

Used by mq85_decode.py. All inputs are measured or scheduled, never QA keys.
"""
import numpy as np

from mq77_policy import sign, require


def combine(n, r, u, v, alpha):
    """Columns are color orders, aligned positive for the screen-right candidate.

    N/R keep the physical name fixed within each pair. A/B keep the text fixed.
    M and C use four inputs. The caller handles the historical pose decoder.
    """
    n, r, u, v, alpha = map(np.asarray, (n, r, u, v, alpha))
    require(alpha.ndim == 1 and np.isin(alpha, [-1, 1]).all(), "alpha slot")
    require(all(x.shape == (alpha.size, 2) and np.isfinite(x).all()
                for x in (n, r, u, v)), "grid")
    use = alpha[:, None] == [-1, 1]  # red names alpha for this color assignment
    a = np.where(use, n, r)
    b = np.where(use, r, n)
    columns = dict(N=n, R=r, A=a, B=b, U=u, V=v,
                   M=np.column_stack((n, r)), C=np.column_stack((u, v)))
    means = {k: z.mean(1) for k, z in columns.items()}
    np.testing.assert_allclose((means["A"]+means["B"])/2, means["M"], atol=1e-12, rtol=0)
    return means


def deploy(state, h, direct, means):
    """Only apply the intervention on reliable pairs, preserving the full panel."""
    state, h, direct = map(np.asarray, (state, h, direct))
    pair = state == 3
    require(state.ndim == 1 and state.shape == direct.shape and h.shape == (pair.sum(),)
            and np.isin(state, [0, -1, 1, 2, 3]).all() and np.isin(h, [-1, 1]).all()
            and np.isin(direct, [-1, 0, 1]).all(), "routes")
    pred = {}
    for name, margin in means.items():
        require(margin.shape == h.shape, "observations")
        side = np.where(abs(state) == 1, state, direct)
        side[pair] = h*sign(margin)
        pred[name] = side
    return pred
