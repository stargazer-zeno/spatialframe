"""Post-hoc S3 audit of geometric ties, duplicate detections and target order.

Usage: RUN ASSET_ROOT. Read the two sealed layout runs. Recompute alternative
bindings from the top three cached detections per noun. Save choices before
joining labels and writing RUN/binding.json. This exploratory control does
not alter upstream predictions, tune thresholds or validate object identities.
"""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from mirrorframe.verification_v4 import iou
from v4_s3_layout import load_kernels, render
from v4_s3_population import checked, write
from v4_s3_replay import inputs, select
from v4_s3_score import paired, verify


def duplicate(points):
    return len(set(map(tuple, points))) != len(points)


def max_overlap(objects):
    return max(iou(a['box'], b['box']) for a, b in itertools.combinations(objects, 2))


def alternative(cache, names):
    """A fixed sensitivity check. Keep the same candidates and confidence product."""
    slots = [cache['detections'][name][:3] for name in names]
    pool = cache['objects']
    def allowed(ids):
        obs = [pool[i] for i in ids]
        return (len(set(ids)) == len(names) and max_overlap(obs) < .90
                and not duplicate([o['p'] for o in obs]))
    feasible = (ids for ids in itertools.product(*slots) if allowed(ids))
    return max(feasible, key=lambda ids: np.prod([pool[i]['score'] for i in ids]), default=None)


def probe(cache, row, other, k):
    ids = tuple(row['ids'])
    if ids != select(cache, row['names']) or list(ids) != other['ids']:
        raise ValueError('selection drift')
    objects = [cache['objects'][i] for i in ids]
    cat = row['category']
    out = dict(max_iou=max_overlap(objects), layout=duplicate([o['p'] for o in objects]),
               reproject=duplicate(other['positions_y_up']), changed_binding=False,
               replacement_missing=False, prediction=row['partition'])
    if out['max_iou'] >= .90 or out['layout']:
        new = alternative(cache, row['names'])
        if new:
            out['changed_binding'] = True
            out['new_ids'] = new
            obs = [cache['objects'][i] for i in new]
            out['prediction'] = render(k, cat, obs, cache['f_px'])[0]['partition']
        else:
            # Leave the initial answer intact. Record all unresolved overlaps.
            out['replacement_missing'] = True
    if cat == 'facing':
        swap = [objects[0], objects[2], objects[1]]
        result, _ = render(k, cat, swap, cache['f_px'])
        answer = result['partition']
        out['swap_back'] = None if answer is None else 1 - answer
    return out


def compare(ids, index, gold, a, b):
    def array(values):
        return np.array([values[i] if values[i] is not None else -1 for i in ids])
    left, right, y = map(array, [a, b, gold])
    return dict(n=len(ids), a_correct=int((left == y).sum()), b_correct=int((right == y).sum()),
                **paired([index[i]['group'] for i in ids], left, right, y))


def breakdown(ids, index, gold, data, stream, extra):
    canvas = {i: data[i].get('partition') for i in ids}
    analytic = {i: data[i].get('continuous') for i in ids}
    both = [i for i in ids if canvas[i] is not None and analytic[i] is not None]
    only = [i for i in ids if canvas[i] is not None and analytic[i] is None]
    same = [i for i in only if extra[i][stream]]
    shared = dict(analytic)
    for uid in only:
        shared[uid] = canvas[uid]
    return dict(common=compare(both, index, gold, canvas, analytic),
                layout_only=len(only), layout_only_correct=sum(canvas[i] == gold[i] for i in only),
                repeated_xyz=len(same), repeated_xyz_correct=sum(canvas[i] == gold[i] for i in same),
                continuous_only=sum(analytic[i] is not None and canvas[i] is None for i in ids),
                common_fallback=compare(ids, index, gold, canvas, shared))


def run_audit(run, root):
    from v4_s0_geometry import Inputs
    index = inputs(run, 'index.json')
    prompts = inputs(run, 'sympl_prompts.json')
    ids = [i for i in prompts if not index[i]['train_overlap']]
    layout, first = verify(run, 'layout', set(prompts))
    other, second = verify(run, 'reproject', set(prompts))
    if second['parent'] != first['traces']:
        raise ValueError('unmatched parent')
    k, source = load_kernels(root), Inputs()
    extra = {}
    for uid in ids:
        if layout[uid]['failure']:
            continue
        asset, = index[uid]['assets']
        extra[uid] = probe(source.geometry(asset), layout[uid], other[uid], k)
    digest = write(run/'binding_choices.json', extra)
    extra = json.loads(checked(run/'binding_choices.json', digest))
    gold = inputs(run, 'gold.json')
    base = {i: layout[i].get('partition') for i in ids}
    shifted = {i: extra.get(i, {}).get('prediction') for i in ids}
    swapped = {i: r['swap_back'] for i, r in extra.items() if 'swap_back' in r}
    result = dict(exploratory=True, choices_sha256=digest, traces=[first['traces'], second['traces']],
                  layout=breakdown(ids, index, gold, layout, 'layout', extra),
                  reproject=breakdown(ids, index, gold, other, 'reproject', extra),
                  swap_vs_base=compare(list(swapped), index, gold, swapped, base),
                  rebind_vs_base=compare(ids, index, gold, shifted, base),
                  above_threshold=sum(r['max_iou'] >= .90 for r in extra.values()),
                  changed_binding=sum(r['changed_binding'] for r in extra.values()),
                  unresolved=sum(r['replacement_missing'] for r in extra.values()))
    print(write(run/'binding.json', result))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run_audit(Path(sys.argv[1]), Path(sys.argv[2]))
