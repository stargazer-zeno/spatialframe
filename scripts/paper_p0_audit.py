"""Audit frozen split bindings and local model files. Run with a P0 output directory."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

HISTORY = Path('/root/nas/spatialframe_tasks/native-joint-evidence-v1')
FROZEN = HISTORY / 'artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91'
MODELS = Path('/root/nas/model')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def splits():
    with Path('data/mirrorqa_dedup_v1/dedup_decisions.csv').open() as stream:
        legacy = {r['image']: r for r in csv.DictReader(stream)}
    raw, kept, effective, result = {}, {}, {}, {}
    fields = ('id', 'image_sha256', 'source_group')
    for name, official in [('train', 'train'), ('dev', 'val'), ('test', 'test')]:
        rows = jsonl(Path('/root/nas/MirrorReasoning/Dataset/vqa_files', official + '.jsonl'))
        raw[name] = {legacy[r['image']]['source_group'] for r in rows}
        path = FROZEN / (name + '.json')
        items = json.loads(path.read_text())
        annotation = Path('data/annotations/native_final_review_v2' if name == 'train'
                          else 'data/annotations/native_official_v3')
        sources = {r['id']: r for r in jsonl(annotation / 'sources.jsonl')
                   if name == 'train' or r['split'] == official}
        assert len(items) == len(sources) == len({r['id'] for r in items})
        for row in items:
            assert all(row[f] == sources[row['id']][f] for f in fields)
            assert row['image_sha256'] == legacy[Path(row['image']).name]['sha256']
        kept[name] = {legacy[Path(r['image']).name]['source_group'] for r in items}
        effective[name] = {f: {r[f] for r in items} for f in fields}
        result[name] = dict(raw_count=len(rows), frozen_count=len(items), sha256=digest(path),
                            unique={f: len(v) for f, v in effective[name].items()})
    for a, b in itertools.combinations(raw, 2):
        result[a + '_' + b] = dict(
            historical_groups=[dict(group=g, retained_splits=[s for s in kept if g in kept[s]])
                               for g in sorted(raw[a] & raw[b])],
            remaining_historical_overlap=sorted(kept[a] & kept[b]),
            frozen_overlap={f: sorted(v & effective[b][f]) for f, v in effective[a].items()})
    return result


def models():
    records = []
    for sub, manifest, key in [('Qwen3.5-4B', '.spatialframe-download.json', 'name'),
                               ('grounding-dino-tiny-a2bb814d', 'download_manifest.json', 'file')]:
        for entry in json.loads((MODELS/sub/manifest).read_text())['files']:
            records.append((MODELS/sub/entry[key], entry['sha256']))
    pose = json.loads((MODELS/'rtmw_pose_manifest.json').read_text())
    records.append((Path(pose['path']), pose['sha256']))
    results = []
    for path, expected in records:
        actual = digest(path)
        results.append(dict(path=str(path), sha256=actual, match=actual == expected))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    dest = parser.parse_args().output
    for filename, build in [('split_audit', splits), ('model_audit', models)]:
        (dest / (filename + '.json')).write_text(json.dumps(build(), indent=2) + '\n')
