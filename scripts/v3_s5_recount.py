"""Recount and seal 600 blind S5 NAS trials. Usage: v3_s5_recount.py RUN.

Checks the complete interleaved schedule, component clocks, arm decisions and
group bootstrap statistics before comparing any predictions or opening gold.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from v3_s1_extract_and_baseline import ROOT, checked, digest, save_new
from v3_s5_latency_probe import ARMS, PARTS, REPORT, SEED, sample_digest


def read_trials(rows, lines):
    if len(lines) != 5*len(rows):
        raise ValueError('incomplete trials')
    output = []
    for i, row in enumerate(rows):
        for j in range(5):
            rec = lines[i*5+j]
            arm = ARMS[(i+j)%5]
            if (rec['arm'] != arm or any(rec[k] != row[k] for k in ('id','frame','source_group'))
                    or type(rec['prediction']) != int or not 0 <= rec['prediction'] < len(row['options'])):
                raise ValueError('trial identity or prediction')
            action, early = rec['action'], rec['early_exit']
            if type(early) != bool or type(action) != int or action not in range(3):
                raise ValueError('invalid action or early exit')
            if (early and (action != 2 or arm not in ARMS[3:])) or (arm in ARMS[:2] and action != (2 if arm == ARMS[1] else 0)):
                raise ValueError('inconsistent decision')
            active = set()
            if arm != ARMS[1]:
                active.add('pre_vlm')
            if arm in ARMS[2:]:
                active.add('route')
                if action:
                    active.add('arbiter')
            if action:
                active.add('2d')
            if action == 2:
                active.update(('3d','render'))
                if not early:
                    active.add('post_vlm')
            values = [rec['t_'+p+'_ms'] for p in PARTS]
            if any(not math.isfinite(v) or (v <= 0 if p in active else v != 0) for p,v in zip(PARTS,values)):
                raise ValueError('inconsistent phase timing')
            if not math.isclose(sum(values), rec['t_total_ms'], rel_tol=1e-12, abs_tol=1e-7):
                raise ValueError('component sum mismatch')
            output.append(rec)
    return output


def paired_ci(delta, groups, draws=2000):
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    sums = np.bincount(idx, weights=delta)
    picks = np.random.default_rng(SEED).integers(len(counts), size=(draws,len(counts)))
    estimates = sums[picks].sum(axis=1)/counts[picks].sum(axis=1)
    return np.quantile(estimates, [.025,.975]).tolist()


def summarize(trials, rows):
    indexed = {(r['id'],r['arm']): r for r in trials}
    result = {}
    for frame in ['all', *sorted({r['frame'] for r in rows})]:
        part = [r for r in rows if frame == 'all' or r['frame'] == frame]
        totals = {arm: np.array([indexed[r['id'],arm]['t_total_ms'] for r in part]) for arm in ARMS}
        cells = result[frame] = {}
        for arm, values in totals.items():
            records = [indexed[r['id'],arm] for r in part]
            counts = Counter(r['action'] for r in records)
            exits = sum(r['early_exit'] for r in records)
            cells[arm] = dict(n=len(values), mean_ms=values.mean(), p50_ms=np.quantile(values,.5),
                p95_ms=np.quantile(values,.95), total_s=values.sum()/1000,
                phase_mean_ms={p:np.mean([r['t_'+p+'_ms'] for r in records]) for p in PARTS},
                action_count=[counts[i] for i in range(3)], action_rate=[counts[i]/len(values) for i in range(3)],
                early_exit_count=exits, early_exit_rate=exits/len(values),
                saved_per_tier2=exits/counts[2] if counts[2] else None,
                compared_to={b:dict(speedup=totals[b].sum()/values.sum(),
                    difference_ms=(values-totals[b]).mean(),
                    difference_ci95_ms=paired_ci(values-totals[b],[r['source_group'] for r in part]))
                    for b in (ARMS[2],ARMS[1])})
    return result


def independent_check(trials, metrics):
    """Recompute cluster draws from per-ID pairs using scalar order statistics."""
    import statistics
    from collections import defaultdict

    def percentile(values, q):
        ordered = sorted(values)
        x = q*(len(ordered)-1)
        return ordered[math.floor(x)]*(1-x%1) + ordered[math.ceil(x)]*(x%1)

    def close(a,b):
        if not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-7):
            raise ValueError(f'independent timing mismatch {a} vs {b}')

    by_id = {(r['id'],r['arm']):r for r in trials}
    for frame,cells in metrics.items():
        for arm,cell in cells.items():
            subset = [r for r in trials if r['arm']==arm and (frame=='all' or r['frame']==frame)]
            times = [r['t_total_ms'] for r in subset]
            close(statistics.mean(times),cell['mean_ms'])
            close(percentile(times,.5),cell['p50_ms'])
            close(percentile(times,.95),cell['p95_ms'])
            close(sum(times)/1000,cell['total_s'])
            for a in range(3):
                close(sum(r['action']==a for r in subset)/len(subset),cell['action_rate'][a])
            close(sum(r['early_exit'] for r in subset)/len(subset),cell['early_exit_rate'])
            for ref,comparison in cell['compared_to'].items():
                clusters = defaultdict(list)
                reference = []
                for r in subset:
                    b = by_id[r['id'],ref]['t_total_ms']
                    reference.append(b)
                    clusters[r['source_group']].append(r['t_total_ms']-b)
                close(sum(reference)/sum(times),comparison['speedup'])
                close(statistics.mean(times)-statistics.mean(reference),comparison['difference_ms'])
                group_lists = [clusters[k] for k in sorted(clusters)]
                rng = np.random.default_rng(SEED)
                draws = []
                for _ in range(2000):
                    ix = rng.integers(len(group_lists),size=len(group_lists))
                    values = [x for i in ix for x in group_lists[i]]
                    draws.append(sum(values)/len(values))
                for q,expected in zip((.025,.975),comparison['difference_ci95_ms']):
                    close(percentile(draws,q),expected)


def recount(run):
    manifest = json.loads(checked(run/'sample.json', digest((REPORT/'sample.json').read_bytes())))
    rows = manifest['rows']
    if len(rows) != 120 or len({r['id'] for r in rows}) != 120 or sample_digest(rows) != manifest['sample_sha256']:
        raise ValueError('sample identity')
    raw = (run/'trials.jsonl').read_bytes()
    trials = read_trials(rows, list(map(json.loads,raw.splitlines())))
    metrics = summarize(trials, rows)
    independent_check(trials,metrics)
    device = json.loads((run/'device.json').read_bytes())
    if not 0 < device['peak_vram_mib'] < device['total_mib']:
        raise ValueError('VRAM preflight')
    seal = dict(run=str(run.resolve()), trials_sha256=digest(raw), sample_sha256=manifest['sample_sha256'],
                trials=len(trials), device_sha256=digest((run/'device.json').read_bytes()))
    save_new(REPORT/'seal.json', seal)
    # Open frozen predictions and scoring data only after durable blind sealing.
    from v3_s4_evaluate import load_sources
    from v3_s5_runtime import S3_HASH
    s3 = json.loads(checked(ROOT/'reports/v3_s3_symguard_rl/seal.json', S3_HASH))
    folder = Path(s3['run'])
    def source(name):
        return checked(folder/name,s3['files'][name])
    order = {uid:i for i,uid in enumerate(json.loads(source('blind/order.json')))}
    import io
    _, gold = load_sources()
    s4report = ROOT/'reports/v3_s4_benchmark_eval'
    s4seal = json.loads(checked(s4report/'seal.json','41af21cae72439bae5f0a97a3885b20aed160aee0c4b295ee736f67c39ab202a'))
    s4 = json.loads(checked(s4report/'metrics.json',s4seal['reports']['metrics.json']))['Qwen3.5-4B']['cells']['Micro9349']['methods']
    table, parity = {}, {}
    with np.load(io.BytesIO(source('policies/Qwen3.5-4B/20261125/blind.npz'))) as frozen:
        for arm in ARMS:
            matches = np.zeros(3,dtype=int)
            correct = 0
            differences = []
            for rec in (r for r in trials if r['arm']==arm):
                uid = rec['id']
                live = np.array([rec['prediction'],rec['action'],int(rec['early_exit'])])
                equal = live == frozen[arm][order[uid+'-clean'],:3]
                matches += equal
                if not equal.all():
                    differences.append(uid)
                correct += rec['prediction']==gold[uid]['answer_index']
            parity[arm] = dict(match_rates=(matches/120).tolist(), mismatch_ids=differences)
            table[arm] = dict(mean_ms=metrics['all'][arm]['mean_ms'], accuracy_120=correct/120,
                              accuracy_9349=s4[arm.removesuffix('-NoEarlyExit')]['per_seed'][0])
    preds = {(r['id'],r['arm']):r for r in trials}
    divergent = [r['id'] for r in rows if preds[r['id'],ARMS[2]]['prediction'] != preds[r['id'],ARMS[4]]['prediction']]
    save_new(REPORT/'latency_metrics.json',dict(metrics=metrics, device=device, pareto=table,
             parity_s3=parity, balanced_prediction_mismatch_ids=divergent))
    save_new(REPORT/'independent_recount.json',dict(seal=seal, metrics=metrics, max_sum_error_ms=max(
        abs(sum(r['t_'+p+'_ms'] for p in PARTS)-r['t_total_ms']) for r in trials)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    recount(parser.parse_args().run)
