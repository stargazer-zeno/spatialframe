"""Audit a restored S0 store against frozen bytes, original images and train overlap.

Usage: python scripts/v4_restore_check.py DATA_ROOT [--originals] [--plan RUN]
Read only restored manifests, pixels and pinned Git digests. With --originals,
write or recheck the S0 original-image index and verify whole-group exclusions.
With --plan, check RUN/{scope,specialist} and all order files. Never score.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path

from v4_s3_population import checked, PINS, MIRROR_TEST

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/v3_s0_readiness'
TRAIN = '5892242881f0694a35dd5941fbfca39fe558dd546eb996572c63ed4dcc523a7f'
DEV = '7330bc7070e11f66b8b9c40a94c69848600cf82f8249a13d5c98b4b3ef170198'


def verify_plan(run):
    from v4_github_check import MANIFEST
    reference = json.loads(checked(ROOT / 'reports/v4_github/data/manifest.json', MANIFEST))
    for folder, filename, key in [('scope', 'population.json', 'scope'), ('specialist', 'plan.json', 'plan')]:
        base = run / folder
        meta = json.loads(checked(base / filename, reference[key]))
        for name, pin in meta['files'].items():
            checked(base / (name + '.json' if key == 'plan' else name), pin)
        print(key, reference[key], meta.get('jobs', meta.get('full')), flush=True)


def check_inputs(root, originals):
    import v3_s0_recount as recount
    recount.ASSETS = root
    pins = json.loads(checked(REPORT / 'seal.json', PINS['seal.json']))['manifests']
    ready = json.loads(checked(REPORT / 'readiness.json', PINS['readiness.json']))
    for name in ('3DSRBench', 'BLINK', 'CV-Bench', 'COMFORT'):
        label = f'sealed_gold/{name}.jsonl'
        checked(root / label, pins[label])
    checked(root / 'sealed_gold/MirrorQA_test.jsonl', MIRROR_TEST['sealed_gold'])
    names = ['MirrorQA_train', 'MirrorQA_dev', 'MirrorQA_test', '3DSRBench', 'BLINK', 'CV-Bench', 'COMFORT']
    pins.update({'public_inputs/MirrorQA_train.jsonl': TRAIN, 'public_inputs/MirrorQA_dev.jsonl': DEV,
                 'public_inputs/MirrorQA_test.jsonl': MIRROR_TEST['public_inputs']})
    groups = defaultdict(dict)
    hits = defaultdict(set)
    overlap_pixels = defaultdict(set)
    original_content = None
    train = set()
    seen = {}
    def pixel(asset):
        p = Path(asset['image'])
        key = asset['image_sha256']
        if p != Path('images') / key[:2] / (key + p.suffix):
            raise ValueError('invalid image path')
        return key, recount.pixel_hash(checked(root / p, key))

    with ThreadPoolExecutor(6) as pool:
        for name in names:
            path = f'public_inputs/{name}.jsonl'
            rows = list(map(json.loads, checked(root / path, pins[path]).splitlines()))
            assets = {}
            for row in rows:
                if set(row) != recount.PUBLIC:
                    raise ValueError('unexpected public fields')
                for image in [row, *row['extra_images']]:
                    key = image['image_sha256']
                    if key not in seen:
                        assets[key] = image
            seen.update(pool.map(pixel, assets.values()))
            for row in rows:
                pixels = {seen[image['image_sha256']] for image in [row, *row['extra_images']]}
                if name == 'MirrorQA_train':
                    train.update(pixels)
                else:
                    bench = row['benchmark']
                    groups[bench][row['id']] = row['source_group']
                    if pixels & train:
                        hits[bench].add(row['id'])
                        overlap_pixels[bench].update(pixels & train)
            print(name, len(rows), 'rows, cumulative unique images', len(seen), flush=True)
    if originals:
        key = 'sealed_gold/3DSRBench.jsonl'
        references = defaultdict(lambda: defaultdict(set))
        for line in checked(root / key, pins[key]).splitlines():
            row = json.loads(line)
            references[row['source']][row['original_image_url']].add(row['id'])
        # The original writer writes its index before the seal comparison.
        # Stage on local scratch and serve random ZIP reads from the same disk.
        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            for source, archive in [('3DSRBench', 'coco_images.zip'), ('HSSD', 'images.zip')]:
                path = Path('raw') / source / archive
                (stage / path).parent.mkdir(parents=True)
                shutil.copyfile(root / path, stage / path)
            recount.ASSETS = stage
            try:
                index, _ = recount.original_3dsr_images(references, train)
                original_content = checked(stage / 'original_3dsr_images.jsonl',
                                           pins['original_3dsr_images.jsonl'])
            finally:
                recount.ASSETS = root
        if index['sha256'] != pins['original_3dsr_images.jsonl']:
            raise ValueError('3DSR original image index drift')
        hits['3DSRBench'].update(index['exclude_ids'])
        overlap_pixels['3DSRBench'].update(index['pixel_sha256'])
        print('original images', index['images'], index['sha256'], flush=True)
    for bench, by_id in groups.items():
        if bench == '3DSRBench' and not originals:
            print('3DSRBench overlap pending original archives')
            continue
        ref = ready['mirrorqa_train_overlap'][bench]
        linked = {by_id[uid] for uid in hits[bench]}
        exclude = sorted(uid for uid, group in by_id.items() if group in linked)
        if (sorted(hits[bench]) != ref['exact_pixel_ids'] or exclude != ref['exclude_ids']
                or sorted(linked) != ref['exclude_source_groups']
                or sorted(overlap_pixels[bench]) != ref['pixel_sha256']):
            raise ValueError(f'train overlap mismatch for {bench}')
        print(bench, 'excluded', len(exclude), flush=True)
    if original_content is not None:
        from v4_restore_mirrorqa import publish
        publish(root / 'original_3dsr_images.jsonl', original_content)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('--originals', action='store_true')
    parser.add_argument('--plan', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.plan:
        verify_plan(args.plan)
    check_inputs(args.data_root, args.originals)
