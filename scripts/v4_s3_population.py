"""Freeze S3 populations. Run with a new RUN path to write RUN/scope.

Read v3 sealed public inputs, answers and the pixel-overlap audit. Split lookup
metadata and labels from question payloads. This does not execute any predictor.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ASSETS = Path('/root/nas/datasets/spatial_benchmarks_v3/v1')
REPORT = Path('reports/v3_s0_readiness')
PINS = {'seal.json': 'f3523f79fe9923fa4a4eb22bb77c32d0397fab2ec0dbd0341e775a133ef33435',
        'readiness.json': 'c7b19b4922b737021bf16e5dc29bd47e579f8812cbc60830b63035baa5fc374d'}
EXPECTED = {'3DSRBench': 5157, 'HSSD': 1666, 'COMFORT': 9360, 'BLINK': 400,
            'CV-Bench': 1850, 'MirrorQA': 1107}


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'unexpected SHA-256 for {path}')
    return data


def write(path, obj):
    raw = (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'))+'\n').encode()
    with path.open('xb') as out:
        out.write(raw)
    return sha256(raw).hexdigest()


def sympl_question(question):
    """Reconstruct the supplementary B.2 transformation only for native front/back."""
    suffix = ' in front of me or behind me?'
    if not question.endswith(suffix):
        raise ValueError('unexpected front/back wording')
    return question[:-len(suffix)] + ' visible or not?'


def population(row, gold):
    name = row['benchmark']
    if name == '3DSRBench':
        return gold['source']
    if name == 'COMFORT' and (gold['ambiguous_reference'] or gold['repeated_endpoint']):
        return None
    if name == 'MirrorQA' and row['subset'] != 'test':
        return None
    return name if name in EXPECTED else None


def freeze(run):
    target = run/'scope'
    target.mkdir(parents=True)
    pins = json.loads(checked(REPORT/'seal.json', PINS['seal.json']))['manifests']
    overlaps = json.loads(checked(REPORT/'readiness.json', PINS['readiness.json']))['mirrorqa_train_overlap']
    metadata, queries, labels, variants = {}, {}, {}, {}
    full, clean, subsets, core, core_clean = (Counter() for _ in range(5))
    for name in ('3DSRBench', 'COMFORT', 'BLINK', 'CV-Bench', 'legacy'):
        def rows(dirname):
            file = f'{dirname}/{name}.jsonl'
            return map(json.loads, checked(ASSETS/file, pins[file]).splitlines())

        for r, g in zip(rows('public_inputs'), rows('sealed_gold'), strict=True):
            uid = r['id']
            if uid != g['id'] or uid in metadata:
                raise ValueError('mismatched or duplicate row')
            dataset = population(r, g)
            if not dataset:
                continue
            if not 0 <= g['answer_index'] < len(r['options']):
                raise ValueError('invalid answer')
            excluded = uid in overlaps[r['benchmark']]['exclude_ids']
            full[dataset] += 1
            clean[dataset] += int(not excluded)
            subsets[f"{dataset}/{r['subset']}"] += 1
            category = g.get('sympl_category')
            if category:
                if dataset != '3DSRBench':
                    raise ValueError('unexpected SymPL source')
                core[category] += 1
                core_clean[category] += int(not excluded)
                variants[uid] = (sympl_question(r['question']) if category == 'visibility'
                                 else r['question'])
            assets = [{k: item[k] for k in ('image', 'image_sha256')}
                      for item in [r, *r['extra_images']]]
            metadata[uid] = dict(dataset=dataset, subset=r['subset'], group=r['source_group'],
                                 assets=assets, train_overlap=excluded, sympl=category)
            queries[uid] = dict(question=r['question'], options=r['options'])
            labels[uid] = g['answer_index']
    if full != EXPECTED or sum(clean.values()) != sum(full.values()) - 21 or len(variants) != 1039:
        raise ValueError('scope drift')
    hashes = {name: write(target/name, payload) for name, payload in
              [('index.json', metadata), ('questions.json', queries), ('gold.json', labels),
               ('sympl_prompts.json', variants)]}
    summary = dict(full=full, disjoint_from_train=clean, full_by_task=subsets,
                   sympl_real=core, sympl_disjoint=core_clean, input_pins=PINS,
                   files=hashes, evidence_verified=False)
    print(write(target/'population.json', summary), full, clean, core, core_clean)


if __name__ == '__main__':
    freeze(Path(sys.argv[1]))
