"""Audit a completed eval_native_sft_v1 run. Usage: report_native_sft_val.py RUN.

Checks predictions against raw letter logits and frozen gold, and writes paired.json.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

from annotation.native_official import rows
from mirrorframe.evaluate import bootstrap
from mirrorframe.io import sha256, write_json


def audit(run):
    dataset = Path('data/annotations/native_official_v3')
    gold = rows(dataset / 'val_gold.jsonl')
    sources = {r['id']:r['source_group'] for r in rows(dataset / 'sources.jsonl') if r['split']=='val'}
    inputs = {r['id']:r for r in rows(dataset / 'val_inputs.jsonl')}
    scores = json.loads((run / 'scores.json').read_text())
    arms = {a:rows(run / f'{a}.jsonl') for a in ('base','sft')}
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    predictions = defaultdict(Counter)
    if len(set(r['id'] for r in gold)) != 556:
        raise ValueError('Invalid gold')
    for g, b, s in zip(gold, arms['base'], arms['sft'], strict=True):
        ident = g['id']
        correct = []
        for name, raw in [('base',b),('sft',s)]:
            values = raw['logits']
            if len(values) != g['n'] or not all(map(math.isfinite, values)):
                raise ValueError('Invalid option logits')
            index = values.index(max(values))
            letter = 'ABCD'[index]
            if (raw['id'],raw['shift'],raw['prediction'],raw['option']) != (
                    ident,0,letter,inputs[ident]['options'][index]):
                raise ValueError('Invalid raw prediction')
            predictions[g['family'],name][letter] += 1
            correct.append(letter == g['answer'])
        before, after = correct
        groups[sources[ident]].append(int(after)-int(before))
        for key in (g['family'],'all'):
            counts[key].update(total=1, base=int(before), sft=int(after),
                               fixed=int(after and not before), broken=int(before and not after))
    for name, official in scores.items():
        if official['correct'] != counts['all'][name] or official['total'] != counts['all']['total']:
            raise ValueError('Mismatch with frozen scorer')
        for family, total in official['by_family_total'].items():
            if (total,official['by_family_correct'][family]) != (counts[family]['total'],counts[family][name]):
                raise ValueError(family)
    write_json(run / 'paired.json', dict(counts=counts, source_groups=len(groups),
               difference_ci95=bootstrap(groups), bootstrap_seed=20260920, bootstrap_draws=2000,
               predictions={f'{k[0]}_{k[1]}':dict(v) for k,v in predictions.items()},
               hashes={name:sha256(run / name) for name in ('protocol.json','scores.json','base.jsonl','sft.jsonl')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    audit(parser.parse_args().run)
