"""Run fixed-perception SymPL geometry on the real 3DSR subset with no answers.

Usage: RUN ASSET_ROOT. Read S3 index and prompts plus SHA-checked v3 geometry.
Write RUN/layout with per-item traces and lossless rendered images. This is
a diagnostic on reused data and does not run the original VLM or perception.
"""
from collections import Counter
import io
import itertools
import json
import re
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from v4_s3_layout import analytic, load_kernels, render
from v4_s3_population import checked, write


SCOPE_SHA = '9842cc92ed30500345ef7c3279a55b93b6cc82e0ee147cc51f9ea226ae9073c6'


def inputs(run, name):
    scope = run/'scope'
    files = json.loads(checked(scope/'population.json', SCOPE_SHA))['files']
    return json.loads(checked(scope/name, files[name]))


def parse(question):
    """Extract names in mention order, without option, source or category fields."""
    q = ' '.join(question.lower().replace('’', "'").split())
    if m := re.search(r'which object is the (.+?) facing towards?, the (.+?) or the (.+?)\?$', q):
        return 'facing', m.groups()
    m = re.search(r"if i stand at the (.+?)'s position facing where it is facing, is the "
                  r"(.+?) (on the left or right of me|visible or not|in front of me or behind me)\?$", q)
    if m:
        return ('left_right' if m[3].startswith('on ') else 'visibility'), (m[1], m[2])
    return None


def select(cache, names):
    """Highest confidence product among distinct boxes in the top three for each phrase."""
    slots = [cache['detections'].get(name, [])[:3] for name in names]
    objects = cache['objects']
    feasible = (ids for ids in itertools.product(*slots)
                if len({tuple(objects[i]['box']) for i in ids}) == len(names))
    return max(feasible, key=lambda ids: np.prod([objects[i]['score'] for i in ids]), default=None)


def diagnose(k, category, names, cache):
    ids = select(cache, names)
    if ids is None:
        return dict(failure='missing_distinct_detections'), None
    objects = [cache['objects'][i] for i in ids]
    if any(objects[0]['oa'].get(a) is None for a in ('azimuth_deg', 'polar_deg')):
        return dict(failure='missing_orientation'), None
    result, image = render(k, category, objects, cache['f_px'])
    points = np.asarray([o['p'] for o in objects]) * [1., -1., 1.]
    mode = np.radians(objects[0]['oa']['azimuth_deg'])
    fused = objects[0]['fusion']['mu_fuse']
    for tag, theta in [('planar_mode', mode), ('planar_fused', fused)]:
        result[tag] = None if theta is None else analytic(
            category, points, np.array([-np.sin(theta), 0., -np.cos(theta)]))
    result.update(ids=ids, names=names, failure=None)
    return result, image


def replay(run, root):
    from v4_s0_geometry import Inputs
    from v4_s3_assets import sha
    index, prompts = (inputs(run, n) for n in ('index.json', 'sympl_prompts.json'))
    k = load_kernels(root)
    data = Inputs()
    public = {r['id']: r for r in data.eval}
    dest = run/'layout'
    dest.mkdir()
    traces = {}
    with ZipFile(dest/'layouts.zip', 'x') as images:
        for uid, q in prompts.items():
            if index[uid]['train_overlap']:
                traces[uid] = dict(failure='train_overlap')
                continue
            r = public[uid]
            if index[uid]['assets'][0]['image_sha256'] != r['image_sha256']:
                raise ValueError('v3 image drift')
            spec = parse(q)
            if spec is None:
                traces[uid] = dict(failure='unsupported_question')
                continue
            if parse(r['question']) != spec:
                raise ValueError('entity or relation changed; recompute observations')
            result, image = diagnose(k, *spec, data.geometry(r))
            traces[uid] = result
            if image is not None:
                buf = io.BytesIO()
                image.save(buf, format='PNG')
                images.writestr(uid+'.png', buf.getvalue())
    digest = write(dest/'traces.json', traces)
    print(digest, Counter(r['failure'] for r in traces.values()))
    print(write(dest/'seal.json', dict(traces=digest, images=sha(dest/'layouts.zip'), scope=SCOPE_SHA)))


if __name__ == '__main__':
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
