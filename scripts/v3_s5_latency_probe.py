"""Prepare the public S5 latency sample or measure it on one gpuq card.

Usage: v3_s5_latency_probe.py prepare|measure RUN. Inputs are the frozen S1
population and public RGB files. Outputs are a sample manifest and NAS trials.
"""
import argparse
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


class Clock:
    """Partition one outer synchronized wall clock at contiguous phase boundaries."""
    def __init__(self, sync, now=perf_counter_ns):
        self.sync, self.now = sync, now
        self.elapsed = dict.fromkeys(PARTS, 0)
        sync()
        self.start = self.last = now()

    def end(self, phase):
        self.sync()
        end = self.now()
        self.elapsed[phase] += end - self.last
        self.last = end

    def record(self):
        return {**{'t_'+k+'_ms': v/1e6 for k,v in self.elapsed.items()},
                't_total_ms': (self.last-self.start)/1e6}


def trial(runtime, row, arm, clock):
    images = runtime.rgb(row)
    early = False
    if arm == ARMS[1]:
        two = runtime.observe2(row, images)
        clock.end('2d')
        geom = runtime.observe3(row, images, two)
        clock.end('3d')
        canvas = runtime.render(row, geom, 'SymPL-Det')
        clock.end('render')
        prediction = runtime.det(canvas)
        clock.end('post_vlm')
        action = 2
    else:
        raw, prediction = runtime.direct(row, images)
        clock.end('pre_vlm')
        action = 0
        if arm != ARMS[0]:
            action, context, prediction = runtime.route(row, raw, arm)
            clock.end('route')
            if action:
                two = runtime.observe2(row, images)
                clock.end('2d')
                if action == 1:
                    prediction = runtime.answer2(row, two, context)
                    clock.end('arbiter')
                elif action == 2:
                    geom = runtime.observe3(row, images, two)
                    clock.end('3d')
                    canvas = runtime.render(row, geom, 'UP-SymPL')
                    clock.end('render')
                    shortcut = runtime.exit_slot(row, canvas, context) if arm != ARMS[2] else None
                    early = shortcut is not None
                    clock.end('arbiter')
                    if early:
                        prediction = shortcut
                    else:
                        logits = runtime.dual(row, images, canvas)
                        clock.end('post_vlm')
                        prediction = runtime.answer3(row, canvas, logits, context)
                        clock.end('arbiter')
                else:
                    raise ValueError('invalid action')
    return dict(id=row['id'], frame=row['frame'], source_group=row['source_group'], arm=arm,
                prediction=int(prediction), action=action, early_exit=early, **clock.record())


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
