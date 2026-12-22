"""Audit the reconstructed S3b inputs or the actual author-demo trace.

Usage: inputs ROOT S3A_RUN OUTPUT or demo ROOT DEMO_DIR OUTPUT. Output is
a compact receipt with no reference labels. Demo checks real call boundaries
and the saved canvas. This does not infer correctness or benchmark accuracy.
"""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_replay import inputs, parse, SCOPE_SHA
from v4_s3b_run import records, example
from v4_s3b_score import geometric_answer


def audit_inputs(root, scope):
    index, native = (inputs(scope, n) for n in ('index.json', 'questions.json'))
    all_rows, disjoint, images, rewritten = Counter(), Counter(), set(), 0
    content = sha256()
    for uid, pixels, prompt in records(root, scope):
        with Image.open(io.BytesIO(pixels)) as im:
            im.convert('RGB').load()
        category, names = parse(prompt)
        if parse(native[uid]['question']) != (category, names):
            raise ValueError('entity or category changed in reconstruction')
        expected = {'left_right': ['on the left', 'on the right'],
                    'visibility': ['in front of', 'behind'], 'facing': list(names[1:])}
        if expected[category] != [s.lower() for s in native[uid]['options']]:
            raise ValueError('native response ordering mismatch')
        rewritten += prompt != native[uid]['question']
        digest = sha256(pixels).hexdigest()
        images.add(digest)
        content.update((uid+digest+sha256(prompt.encode()).hexdigest()).encode())
        all_rows[category] += 1
        disjoint[category] += int(not index[uid]['train_overlap'])
    if sum(disjoint.values()) != 1029 or rewritten != 344:
        raise ValueError('unexpected scope')
    return dict(scope=SCOPE_SHA, ordered_inputs=content.hexdigest(), images=len(images),
                population=all_rows, disjoint=disjoint, rewritten=rewritten)


def audit_demo(root, dest):
    seal = json.loads((dest/'seal.json').read_bytes())
    if seal['scope'] is not None or seal['n'] != 1 or seal['device'] != 'cpu':
        raise ValueError('not a CPU example')
    for script in ('v4_s3b_run.py', 'v4_s3b_runtime.py'):
        if sha(Path(__file__).with_name(script)) != seal['code'][script]:
            raise ValueError('demo implementation changed')
    trace = json.loads(checked(dest/'traces.jsonl', seal['files']['traces.jsonl']))
    raw, prompt = example(root)
    if (trace['uid'] != 'author_demo' or trace['image'] != sha256(raw).hexdigest()
            or trace['prompt'] != sha256(prompt.encode()).hexdigest()):
        raise ValueError('not the original example')
    calls = trace['calls']
    scene = trace['scene']
    if trace.get('exception') or trace['answer'] not in ('Left', 'Right'):
        raise ValueError('missing prediction')
    if len(trace['boxes']) != 2 or len(calls) < 6 or any(c['images'] for c in calls[:3]):
        raise ValueError('missing parsing or instance selection')
    if trace['viewer'] not in scene or trace['category'] != 'left_right':
        raise ValueError('missing viewer or category')
    for box, call in zip(trace['boxes'], calls[-3:-1], strict=True):
        if not (1 <= box['count'] <= 5 and len(call['images']) == 1
                and len(box['selected']) == 4 and box['name'] in scene):
            raise ValueError('invalid detector trace')
        if not np.isfinite(scene[box['name']]['position']).all():
            raise ValueError('non-finite depth')
    orientation = scene[trace['viewer']]['orientation']
    if not np.isclose(np.linalg.norm(orientation), 1.):
        raise ValueError('invalid orientation')
    canvas = checked(dest/'layout.png', seal['files']['layout.png'])
    with Image.open(io.BytesIO(canvas)) as im:
        if (im.size != (512, 512) or len(calls[-1]['images']) != 1
                or sha256(im.tobytes()).hexdigest() != calls[-1]['images'][0]['rgb']):
            raise ValueError('layout and actual model input differ')
        colors = {rgb for count, rgb in im.convert('RGB').getcolors()}
        if not {(255, 0, 0), (255, 255, 0), (0, 0, 0)} <= colors:
            raise ValueError('incomplete canvas')
    return dict(example_only=True, evidence_verified=False, run=str(dest), seal=seal,
                trace=trace, analytic=geometric_answer(trace))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['demo', 'inputs'])
    parser.add_argument('root', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    verify = audit_inputs if args.action == 'inputs' else audit_demo
    print(write(args.output, verify(args.root, args.source)))
