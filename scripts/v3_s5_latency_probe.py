"""Prepare the public S5 latency sample or measure it on one gpuq card.

Usage: v3_s5_latency_probe.py prepare|measure RUN. Inputs are the frozen S1
population and public RGB files. Outputs are a sample manifest and NAS trials.
"""
import argparse
import copy
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter_ns

from mirrorframe.spatial_grammar_v3 import parse_spatial_query
from v3_s1_baselines import population
from v3_s1_extract_and_baseline import ASSETS, ROOT, checked, digest, save_new

REPORT = ROOT / 'reports/v3_s5_latency'
SEED = 20260920
ARMS = ('Direct-Cyclic', 'SymPL-Det', 'SymGuard-RL-Balanced-NoEarlyExit',
        'SymGuard-RL-High', 'SymGuard-RL-Balanced')
PARTS = ('pre_vlm', 'route', '2d', '3d', 'render', 'post_vlm', 'arbiter')
# Largest remainder proportional allocation within each specified benchmark.
QUOTAS = (
    ('MirrorQA', 'F_BODY', ('test',), 20),
    ('P5-CrossConsensus', 'F_BODY', ('body',), 10),
    ('CV-Bench', 'F_CAM', ('Relation', 'Depth', 'Distance'), 20),
    ('P5-CrossConsensus', 'F_CAM', ('screen',), 10),
    ('3DSRBench', 'F_ALLO', ('orientation_on_the_left', 'orientation_in_front_of', 'multi_object_facing'), 20),
    ('COMFORT', 'F_ALLO', ('addressee', 'intrinsic'), 10),
    ('BLINK', 'F_XVIEW', ('Multi-view_Reasoning',), 30),
)


def sample_digest(rows):
    return digest(json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode())


def prepare(run):
    source = ROOT / 'reports/v3_s1_up_sympl'
    public = [r for r in population(source) if (r['benchmark'], r['subset']) != ('MirrorQA', 'train')]
    if len({r['id'] for r in public}) != len(public) or len(public) != 9905:
        raise ValueError('official denominator changed')
    rng = random.Random(SEED)
    rows = []
    for benchmark, frame, subsets, count in QUOTAS:
        pools = [[r for r in public if (r['benchmark'], r['subset']) == (benchmark, sub)
                  and parse_spatial_query(r).frame == frame] for sub in subsets]
        total = sum(map(len, pools))
        slots = [len(pool)*count//total for pool in pools]
        rank = sorted(range(len(pools)), key=lambda i: -(len(pools[i])*count % total))
        for i in rank[:count-sum(slots)]:
            slots[i] += 1
        for pool, n in zip(pools, slots):
            if n < 1:
                raise ValueError('empty required sub-stratum')
            for row in rng.sample(sorted(pool, key=lambda r: r['id']), n):
                entry = {k: row[k] for k in ('id','benchmark','subset','source_group','question',
                                              'options','image','image_sha256','extra_images')}
                for asset in [entry, *entry['extra_images']]:
                    checked(ASSETS / asset['image'], asset['image_sha256'])
                if frame == 'F_XVIEW' and not entry['extra_images']:
                    raise ValueError('missing second view')
                rows.append(dict(entry, frame=frame, relation=parse_spatial_query(row).relation))
    rng.shuffle(rows)
    if len(rows) != 120 or set(Counter(r['frame'] for r in rows).values()) != {30}:
        raise ValueError('sample coverage')
    manifest = dict(seed=SEED, population=len(public), rows=rows, sample_sha256=sample_digest(rows),
                    protocol_sha256=digest((source/'protocol_eval_v3.json').read_bytes()))
    run.mkdir(parents=True, exist_ok=False)
    REPORT.mkdir(parents=True, exist_ok=True)
    save_new(run/'sample.json', manifest)
    save_new(REPORT/'sample.json', manifest)


def needs_selector(row):
    return row['frame'] == 'F_BODY' and row['benchmark'].startswith(('MirrorQA', 'P5'))


def group_trials(rows, arm, runtime, resident, sync, *, smoke=False, now=perf_counter_ns):
    """Carry only a single arm's per-question CPU intermediates between model loads."""
    states = [dict(row=row, action=int(arm == ARMS[1])*2, early_exit=False,
                   elapsed=dict.fromkeys(PARTS, 0)) for row in rows]

    def call(state, part, fn, *args):
        sync()
        start = now()
        value = fn(*args)
        sync()
        state['elapsed'][part] += now() - start
        return value

    def pre(state):
        row = state['row']
        def direct():
            state['images'] = runtime.rgb(row)
            return runtime.direct(row, state['images'])
        raw, state['prediction'] = call(state, 'pre_vlm', direct)
        if arm in ARMS[2:]:
            action, state['ctx'], state['prediction'] = call(state, 'route', runtime.route, row, raw, arm)
            state['action'] = 2 if smoke else action

    def detect(state):
        row = state['row']
        def observe():
            if arm == ARMS[1]:
                state['images'] = runtime.rgb(row)
            return runtime.observe2(row, state['images'])
        state['two'] = call(state, '2d', observe)
        if state['action'] == 1 and not needs_selector(row):
            state['prediction'] = call(state, 'arbiter', runtime.answer2, row, state['two'], state['ctx'])

    def select(state):
        row = state['row']
        call(state, '2d', runtime.select, row, state['images'], state['two'])
        if state['action'] == 1 or smoke:
            state['prediction'] = call(state, 'arbiter', runtime.answer2, row, copy.deepcopy(state['two'])
                                       if smoke else state['two'], state['ctx'])

    def geometry(state):
        row = state['row']
        frames = call(state, '3d', runtime.observe3, row, state['images'], state['two'])
        mode = 'SymPL-Det' if arm == ARMS[1] else 'UP-SymPL'
        canvas = state['canvas'] = call(state, 'render', runtime.render, row, frames, mode)
        if arm in ARMS[3:]:
            shortcut = call(state, 'arbiter', runtime.exit_slot, row, canvas, state['ctx'])
            if shortcut is not None and not smoke:
                state.update(prediction=shortcut, early_exit=True)

    def post(state):
        row, canvas = state['row'], state['canvas']
        if arm == ARMS[1]:
            state['prediction'] = call(state, 'post_vlm', runtime.det, canvas)
        else:
            logits = call(state, 'post_vlm', runtime.dual, row, state['images'], canvas)
            state['prediction'] = call(state, 'arbiter', runtime.answer3, row, canvas, logits, state['ctx'])

    def phase(name, selected, fn):
        if selected:
            with resident(name, arm, len(selected)) as check:
                for i in range(2):
                    fn(copy.deepcopy(selected[i % len(selected)]))
                sync()
                check()
                for state in selected:
                    check()
                    fn(state)
                    check()

    if arm != ARMS[1]:
        phase('A', states, pre)
    active = [s for s in states if s['action'] >= 1]
    phase('B1', active, detect)
    phase('B2', [s for s in active if needs_selector(s['row'])], select)
    tier2 = [s for s in active if s['action'] == 2]
    phase('C', tier2, geometry)
    phase('D', [s for s in tier2 if not s['early_exit']], post)
    records = []
    for state in states:
        row = state['row']
        times = {'t_'+k+'_ms': v/1e6 for k,v in state['elapsed'].items()}
        records.append(dict(id=row['id'], frame=row['frame'], source_group=row['source_group'],
                            arm=arm, action=state['action'], early_exit=state['early_exit'],
                            prediction=int(state['prediction']), t_total_ms=sum(times.values()), **times))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare','measure'))
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.run)
    else:
        from v3_s5_runtime import measure
        measure(args.run)
