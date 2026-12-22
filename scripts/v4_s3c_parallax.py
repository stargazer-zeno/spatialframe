"""Post-hoc BLINK camera diagnostic. Use predict S3A_RUN NEW_OUTPUT, then
score S3A_RUN OUTPUT S3C_RUN. Consume two RGB views and v3 per-view depths.
Seal forward/reverse answers separately from the original, unchanged run.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3c_natural import pixels
from v4_s3c_score import answer, table, verify


def contrast(flow, depth):
    """Subtract far flow from near flow. A rightward translation moves near points left."""
    keep = np.isfinite(depth) & (depth > 0) & np.isfinite(flow)
    x, z = flow[keep], depth[keep]
    k = len(z)//3
    if k < 2:
        return None
    order = np.argsort(z, kind='stable')
    near, far = order[:k], order[-k:]
    if z[near[-1]] >= z[far[0]]:
        return None
    return float(np.median(x[near])-np.median(x[far]))


def semantic(d):
    if d is None or abs(d) < 1e-6:
        return None
    return 'right' if d < 0 else 'left'


def features(rgb, depth):
    if rgb.shape[:2] != depth.shape:
        raise ValueError('unaligned depth')
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    points, desc = cv2.SIFT_create(nfeatures=900).detectAndCompute(cv2.resize(gray, (512, 384)), None)
    xy = np.asarray([p.pt for p in points], dtype=np.float32).reshape(-1, 2)
    z = cv2.resize(depth.astype(np.float32), (512, 384), interpolation=cv2.INTER_NEAREST)
    x, y = xy.astype(int).T
    return xy, desc, z[y, x]


def estimate(first, second):
    x, f, z = first
    y, g, _ = second
    if f is None or g is None or len(g) < 2:
        return dict(matches=0, difference=None)
    matches = [m for m, n in cv2.BFMatcher().knnMatch(f, g, k=2) if m.distance < .76*n.distance]
    u = np.asarray([m.queryIdx for m in matches], dtype=int)
    v = np.asarray([m.trainIdx for m in matches], dtype=int)
    return dict(matches=len(u), difference=contrast(y[v, 0]-x[u, 0], z[u]))


def keys(index):
    ids = sorted(i for i, r in index.items() if r['dataset'] == 'BLINK' and r['subset'] == 'Multi-view_Reasoning')
    if len(ids) != 133:
        raise ValueError('scope drift')
    return ids


def predict(scope, out):
    from v4_s0_geometry import Inputs
    import v3_s2_build_corpus as v3
    cv2.setNumThreads(1)
    index = inputs(scope, 'index.json')
    ids = keys(index)
    out.mkdir(parents=True)
    src = [Path(__file__), Path('scripts/v4_s3c_natural.py'), Path(v3.__file__)]
    code = {p.name: sha(p) for p in src}
    pin = write(out/'protocol.json', dict(post_hoc=True, scope=SCOPE_SHA, n=len(ids), code=code,
                                         perception=sha(v3.REPORT/'blind_seal.json'), evidence_verified=False))
    data = Inputs()

    def diagnostic(i):
        a, b = [features(pixels(asset), data.depth(asset['image_sha256'])[0]) for asset in index[i]['assets']]
        return dict(forward=estimate(a, b), reverse=estimate(b, a))

    with ThreadPoolExecutor(4) as pool:
        result = dict(zip(ids, pool.map(diagnostic, ids), strict=True))
    if code != {p.name: sha(p) for p in src}:
        raise ValueError('source changed')
    digest = write(out/'predictions.json', result)
    print(write(out/'seal.json', dict(protocol=pin, files={'predictions.json': digest})))


def score(scope, out, run):
    index, questions = (inputs(scope, name) for name in ('index.json','questions.json'))
    ids = keys(index)
    raw, proto, seal = verify(out, ids)
    prev, _, _ = verify(run/'natural', [i for i, r in index.items() if r['dataset'] in ('CV-Bench','BLINK')])
    pred, supported, reversed_count = {}, 0, 0
    for i in ids:
        q = questions[i]
        baseline = prev['predictions.json'][i]
        x = raw['predictions.json'][i]
        fwd, rev = (semantic(x[d]['difference']) for d in ('forward','reverse'))
        if fwd is not None and rev is not None:
            supported += 1
            reversed_count += int(fwd != rev)
        pred[i] = dict(parallax=answer(q, fwd), affine=answer(q, baseline['answer']),
                       median=answer(q, baseline['control']))
    summary = table(ids, index, pred, inputs(scope, 'gold.json'), ['parallax','affine','median'])
    summary.update(both_directions=supported, reversed_count=reversed_count, protocol=proto,
                   seal=seal, seal_sha256=sha(out/'seal.json'), baseline_sha256=sha(run/'natural/seal.json'))
    print(write(out/'parallax.json', summary))


if __name__ == '__main__':
    {'predict': predict, 'score': score}[sys.argv[1]](*map(Path, sys.argv[2:]))
