"""Run geometric diagnostics for the S3 CV-Bench and BLINK populations.

Usage: S3A_RUN NEW_OUTPUT. Read hashed inputs, images and v3 perception only.
Write one sealed record per question including failures and simple controls.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

from mirrorframe import metric_tools_v4 as mt
from v4_s3_assets import sha
from v4_s3_population import ASSETS, checked, write
from v4_s3_replay import inputs, SCOPE_SHA


def filter_cache(cache, nouns):
    """Expose only observations for the entities requested by the parser."""
    objects, detections = [], {}
    for name in sorted(set(nouns)):
        detections[name] = []
        for i in cache['detections'].get(name, [])[:3]:
            row = cache['objects'][i]
            item = {k: row[k] for k in ('box', 'score', 'p')}
            item['oa'] = {'azimuth_deg': (row.get('oa') or {}).get('azimuth_deg')}
            detections[name].append(len(objects))
            objects.append(item)
    return dict(size=cache['size'], objects=objects, detections=detections)


def pixels(asset):
    with Image.open(io.BytesIO(checked(ASSETS/asset['image'], asset['image_sha256']))) as img:
        return np.asarray(img.convert('RGB'))


def solve(query, assets, data):
    if query.tool == 'motion':
        return mt.motion([pixels(a) for a in assets])
    asset, = assets
    if query.tool in ('depth', 'distance'):
        rgb = pixels(asset)
        depth, focal = data.depth(asset['image_sha256'])
        if depth.shape != rgb.shape[:2]:
            raise ValueError('depth misaligned')
        return mt.ranges(query, rgb, depth.astype(np.float32), focal)
    cache = filter_cache(data.geometry(asset), query.nouns)
    if query.tool == 'points':
        return mt.printed_points(cache)
    if query.tool == 'predicate':
        return mt.predicate(query, cache)
    if query.tool == 'direction':
        return mt.relation(query, pixels(asset) if query.marked else None, cache)
    return None, None, 'unsupported'


def execute(scope, out):
    from v4_s0_geometry import Inputs
    import v3_s2_build_corpus as v3
    out.mkdir(parents=True)
    cv2.setNumThreads(1)
    index, questions = (inputs(scope, f) for f in ('index.json', 'questions.json'))
    keys = sorted(i for i, r in index.items() if r['dataset'] in ('CV-Bench', 'BLINK'))
    if len(keys) != 2250:
        raise ValueError('population drift')
    src = [Path(__file__), Path(mt.__file__), Path(v3.__file__),
           Path('src/mirrorframe/verification_v4.py')]
    code = {p.name: sha(p) for p in src}
    protocol = dict(scope=SCOPE_SHA, n=len(keys), code=code, evidence_verified=False,
                    perception=sha(v3.REPORT/'blind_seal.json'), threads=4, opencv=cv2.__version__)
    pin = write(out/'protocol.json', protocol)
    start = time.perf_counter()
    data = Inputs()

    def predict(i):
        row = questions[i]
        vocab = frozenset(o.lower() for o in row['options'])
        q = mt.parse(row['question'], vocab)
        answer, control, reason = solve(q, index[i]['assets'], data)
        if any(v is not None and v not in vocab for v in (answer, control)):
            raise ValueError('unknown semantic answer')
        return dict(tool=q.tool, marked=q.marked, answer=answer, control=control, reason=reason)

    records = {}
    with ThreadPoolExecutor(4) as pool:
        for i, result in zip(keys, pool.map(predict, keys), strict=True):
            records[i] = result
            if len(records) % 250 == 0:
                print(len(records), time.perf_counter()-start, flush=True)
    print(Counter(r['reason'] for r in records.values()))
    if code != {p.name: sha(p) for p in src}:
        raise ValueError('source changed')
    files = {'predictions.json': write(out/'predictions.json', records)}
    print(write(out/'seal.json', dict(protocol=pin, files=files, elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    execute(*map(Path, sys.argv[1:]))
