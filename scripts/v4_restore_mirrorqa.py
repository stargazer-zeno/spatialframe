"""Restore MirrorQA to a private versioned dataset root, never to a Git checkout.

Usage: python scripts/v4_restore_mirrorqa.py DATA_ROOT [--fetch]
Read the Git image ledger, official splits and original checksums. Use only the
pinned upstream for missing pixels. Write a content-addressed image store,
public queries, separate sealed labels and the exact training supervision.
No tool observations, historical runs or P5 inputs are inferred.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MIRROR = ROOT / 'data/mirrorqa_dedup_v1'
REV = '2b71c2f328d1bdab0179a48114b8d66e2d9b3c21'
BASE = f'https://raw.githubusercontent.com/stargazer-zeno/MirrorQA/{REV}/Dataset/images/'
SPLITS = {'train': ('native_final_review_v2', 'train', 2247),
          'dev': ('native_official_v3', 'val', 556),
          'test': ('native_official_v3', 'test', 1107)}


def digest(data):
    return sha256(data).hexdigest()


def checked(data, expected):
    if digest(data) != expected:
        raise ValueError(f'digest mismatch, expected {expected}')
    return data


def publish(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'conflicting file {path}')
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    # NIOFS does not support hard links. Only one writer owns a release.
    # Keep interrupted writes outside the published namespace.
    with NamedTemporaryFile(dir=path.parent, prefix='.restore-', delete=False) as stream:
        stream.write(data)
    pending = Path(stream.name)
    if path.exists():
        raise FileExistsError(f'concurrent publish, preserved {pending}')
    pending.rename(path)


def release(folder, name):
    directory = ROOT / 'data/annotations' / folder
    pin = json.loads((directory / 'manifest.json').read_bytes())['outputs'][name]
    return list(map(json.loads, checked((directory / name).read_bytes(), pin).splitlines()))


def unique(rows):
    index = {row['id']: row for row in rows}
    if len(rows) != len(index):
        raise ValueError('duplicate row ID')
    return index


def restore_images(target, ledger, fetch):
    """One exact byte stream per SHA. Never substitute a near duplicate."""
    names = {}
    for row in ledger:
        name = row['image']
        if not name or Path(name).name != name:
            raise ValueError('unsafe source name')
        names.setdefault(row['sha256'], []).append(name)
    available = {p.name for p in (MIRROR / 'images').iterdir() if p.is_file()}

    def get(item):
        key, aliases = item
        local = next((s for s in aliases if s in available), None)
        candidates = list((target / 'images' / key[:2]).glob(key + '.*'))
        if candidates:
            existing, = candidates
            data = checked(existing.read_bytes(), key)
        elif local:
            data = checked((MIRROR / 'images' / local).read_bytes(), key)
        elif fetch:
            with urlopen(BASE + quote(aliases[0]), timeout=45) as stream:
                data = checked(stream.read(16 << 20), key)
        else:
            raise FileNotFoundError(aliases[0])
        with Image.open(BytesIO(data)) as im:
            im.load()
            rel = f'images/{key[:2]}/{key}.{im.format.lower()}'
        if not candidates:
            publish(target / rel, data)
        elif existing != target / rel:
            raise ValueError('incorrect image suffix')
        return key, dict(image=rel, image_sha256=key)

    with ThreadPoolExecutor(6) as pool:
        result = dict(pool.map(get, sorted(names.items(), key=lambda kv: any(s in available for s in kv[1]))))
    return result


def restore(target, fetch):
    from v2_r0_setup import partition
    from v3_s0_setup import record, letter
    with (MIRROR / 'dedup_decisions.csv').open() as stream:
        ledger = list(csv.DictReader(stream))
    families = {r['image']: r['family'] for r in ledger}
    if len(families) != 5549 or len({r['sha256'] for r in ledger}) != 5518:
        raise ValueError('unexpected MirrorQA ledger')
    images = restore_images(target, ledger, fetch)
    raw = target / 'raw/MirrorQA'
    index = {r['image']: images[r['sha256']]['image'] for r in ledger}
    publish(raw / 'image_index.json', json.dumps(index, sort_keys=True, indent=2).encode())
    print('MirrorQA', REV, len(index), 'names', len(images), 'image hashes', flush=True)
    for split, (folder, prefix, count) in SPLITS.items():
        inputs = unique(release(folder, prefix + '_inputs.jsonl'))
        sources = unique(release(folder, 'sources.jsonl'))
        gold = unique(release(folder, prefix + '_gold.jsonl'))
        if len(inputs) != count or inputs.keys() != gold.keys() or not inputs.keys() <= sources.keys():
            raise ValueError('split mismatch')
        folds = {}
        if split == 'train':
            rows = [dict(id=k, family=families[Path(row['image']).name],
                         **{i: sources[k][i] for i in ('source_group', 'image_sha256')})
                    for k, row in inputs.items()]
            ref = ROOT / 'reports/v2_r0_readiness/train_5fold.json'
            pin = json.loads((ref.parent / 'seal.json').read_bytes())[ref.name]
            expected = checked(ref.read_bytes(), pin)
            rebuilt = (json.dumps(partition(rows), ensure_ascii=False, sort_keys=True, indent=1)+'\n').encode()
            if rebuilt != expected:
                raise ValueError('fold drift')
            folds = {r['id']: r['fold'] for r in json.loads(expected)}
            axis = {k: 'ABCD'[:len(row['options'])].index(gold[k]['answer']) for k, row in inputs.items()}
            seal = json.loads((ROOT / 'reports/interactive_grpo_v2/protocol.json').read_bytes())
            payload = checked(json.dumps(axis, allow_nan=False).encode(), seal['files']['supervision.json'])
            publish(target / 'sealed_gold/supervision.json', payload)
            print('training axis', digest(payload), 'folds', pin, flush=True)
        streams = {'public_inputs': [], 'sealed_gold': []}
        for k, row in inputs.items():
            src = sources[k]
            asset = images[src['image_sha256']]
            if index[Path(row['image']).name] != asset['image'] or len(row['options']) != gold[k]['n']:
                raise ValueError('image or options mismatch')
            pair = record('MirrorQA', split, k, row['question'], row['options'], asset,
                          src['source_group'], letter(gold[k]['answer']),
                          **({'fold': folds[k]} if folds else {}))
            for lines, item in zip(streams.values(), pair, strict=True):
                lines.append(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
        for folder_name, lines in streams.items():
            data = ''.join(lines).encode()
            publish(target / folder_name / ('MirrorQA_' + split + '.jsonl'), data)
            print(folder_name, split, len(lines), digest(data), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    restore(args.data_root.resolve(), args.fetch)
