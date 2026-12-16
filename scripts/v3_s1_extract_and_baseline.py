"""Freeze public S1 evaluation IDs with S0 exclusions before geometry or inference.

Run with 'freeze REPORT_DIR'. Reads S0-attested public manifests and COMFORT
rotation metadata. P5 aliases preserve both evaluation denominators.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path('/root/nas/datasets/spatial_benchmarks_v3/v1')
S0 = ROOT/'reports/v3_s0_readiness'
CORE = {'orientation_in_front_of', 'orientation_on_the_left', 'multi_object_facing'}
SEED = 20260920


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, sha):
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError(f'digest mismatch: {path}')
    return data


def save_new(path, obj):
    data = (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=1, allow_nan=False)+'\n').encode()
    if path.exists():
        checked(path, digest(data))
    else:
        with path.open('xb') as stream:
            stream.write(data)
    return digest(data)


def inputs(s0=S0):
    seal = json.loads(checked(s0/'seal.json','f3523f79fe9923fa4a4eb22bb77c32d0397fab2ec0dbd0341e775a133ef33435'))
    audit = json.loads(checked(s0/'readiness.json', seal['reports']['readiness.json']))
    excluded = set()
    for entry in audit['mirrorqa_train_overlap'].values():
        if entry['remaining_train_pixel_count_after_exclusions'] != 0:
            raise ValueError('unresolved train overlap')
        excluded.update(entry['exclude_ids'])
    rows = []
    for name, sha in seal['manifests'].items():
        if name.startswith('public_inputs/'):
            rows.extend(r for r in map(json.loads, checked(ASSETS/name, sha).splitlines())
                        if r['id'] not in excluded)
    return rows


def comfort_ids():
    keep = {}
    for path in sorted((ASSETS/'raw/COMFORT').glob('comfort*.zip')):
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if not member.endswith('/config.json') or '__MACOSX' in member:
                    continue
                group = path.stem+'/'+member.rsplit('/',1)[0]
                angles = set()
                for name, angle in json.loads(archive.read(member))['mapping'].items():
                    angle %= 360
                    if int(Path(name).stem)==36 or angle % 30:
                        continue
                    angles.add(angle)
                    for frame in ('camera','addressee','intrinsic'):
                        uid = digest(f'COMFORT|{frame}|{group}/{name}'.encode())
                        keep[uid] = angle
                if angles != set(range(0,360,30)):
                    raise ValueError(group)
    return keep


def select(rows, angles):
    groups = defaultdict(lambda: defaultdict(list))
    selected, aliases, p5 = [], {}, {}
    for r in sorted(rows, key=lambda r:r['id']):
        b, sub, uid = r['benchmark'], r['subset'], r['id']
        if b == 'COMFORT' and uid not in angles:
            continue
        if b == '3DSRBench' and sub not in CORE:
            if sub == 'height_higher' or sub.startswith('multi_object_'):
                groups[sub][r['source_group']].append(r)
            continue
        if b.startswith('P5-'):
            key = (r['image_sha256'], sub, r['question'], tuple(r['options']))
            if key in p5:
                aliases[uid] = p5[key]
                continue
            p5[key] = uid
        selected.append(r)
    for sub, bucket in sorted(groups.items()):
        count = 0
        for group in sorted(bucket, key=lambda g:digest(f'{SEED}/{sub}/{g}'.encode())):
            selected.extend(bucket[group])
            count += len(bucket[group])
            if count >= 150:
                break
    return sorted(selected, key=lambda r:r['id']), aliases


def freeze(folder):
    rows = inputs()
    angles = comfort_ids()
    selected, aliases = select(rows, angles)
    counts = Counter(r['benchmark'] for r in selected)
    p5_count = sum(v for b,v in counts.items() if b.startswith('P5-'))
    if (counts['MirrorQA'], p5_count, counts['COMFORT'], counts['CV-Bench'], counts['BLINK']) != (3910,710,3120,1849,400):
        raise ValueError(counts)
    folder.mkdir(parents=True, exist_ok=True)
    sha = save_new(folder/'protocol_eval_v3.json', dict(ids=[r['id'] for r in selected], p5_aliases=aliases,
                  comfort_angles={r['id']:angles[r['id']] for r in selected if r['id'] in angles}))
    save_new(folder/'protocol.json',dict(stage='S1', seed=SEED, counts=counts, ordered_manifest_sha256=sha,
             training='MirrorQA/train only in S2/S3', s1_scoring=['MirrorQA/dev'],
             controls='150 questions per height or non-core multi-object stratum, include final source group',
             external_gold_open_stage='S4', models=['Qwen2.5-VL-7B-Instruct','Qwen3.5-4B'],
             external_blind=['Direct-Cyclic','SymPL-Det'], dev_methods=['Direct-Cyclic','SymPL-Det','UP-SymPL-Geo']))
    return selected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze','extract','supplement','layouts','forward'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('--report',type=Path,default=ROOT/'reports/v3_s1_up_sympl')
    parser.add_argument('--model',choices=['Qwen2.5-VL-7B-Instruct','Qwen3.5-4B'])
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.folder)
    elif args.command == "extract":
        from v3_s1_perception import extract
        extract(args.folder, args.report)

    elif args.command == "supplement":
        from v3_s1_supplement import supplement
        supplement(args.folder,args.report)
    elif args.command == "layouts":
        from v3_s1_baselines import layouts
        layouts(args.folder,args.report)
    else:
        from v3_s1_baselines import forward
        forward(args.folder,args.report,args.model)
