"""Freeze R0 on CPU. Run python scripts/v2_r0_setup.py from the v2 checkout.

Reads sealed NAS splits, asset manifests, public drafts and two machine receipts.
Writes a fresh UTC/host run and identical compact benchmark manifests and seal.
"""
import gzip
import hashlib
import itertools
import json
import random
import shutil
import socket
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from paper_p5_consensus import explicit_choice

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / 'ag-agent-paper-v1'
RUNS = OLD / 'artifacts/runs'
COL = RUNS / 'p5_collection_20261209T005550Z_pengxingchen-91'
KIMI = RUNS / 'p5_gemini_consensus_20261209T051514Z_pengxingchen-91'
FROZEN = ROOT.parent / 'native-joint-evidence-v1/artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91'
REPORT = ROOT / 'reports/v2_r0_readiness'
FIELDS = ('id', 'source_group', 'image_sha256')
TAG = dict(evidence_verified=False, human_review=None,
           label_provenance='gpt41_kimi_k25_strict_consensus_zero_gemini')


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=1, sort_keys=True)
        stream.write('\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def checked(path, expected):
    require(sha(path) == expected, path)
    return expected


def report(stage, name):
    return read(ROOT / 'reports' / stage / name)


def audit():
    """Verify bytes against historical anchors, reusing Qwen shard attestations."""
    files = {}

    def bind(path, expected):
        files[str(path)] = checked(path, expected)

    p0 = report('paper_p0_readiness', 'P0_readiness.json')
    p4 = report('paper_p4_scale_9b', 'audit.json')
    collection = report('paper_p5_collection', 'audit.json')
    for name, digest in collection['receipts'].items():
        bind(COL / name, digest)
    for name, digest in read(COL / 'method_freeze.json')['assets'].items():
        bind(OLD / name, digest)
    packed = collection['custodian_only_machine_labels']
    bind(Path(packed['path']), packed['sha256'])
    models = Path('/root/nas/model')
    recorded = {r['path']: r['sha256'] for r in p0['model_files'] if r['match']}
    shards = {}
    for size in ('4B', '9B'):
        base = models / ('Qwen3.5-' + size)
        manifest = read(base / '.spatialframe-download.json')
        require(manifest['status'] == 'complete', base)
        for entry in manifest['files']:
            path = base / entry['name']
            if path.suffix == '.safetensors':
                expected = (recorded[str(path)] if size == '4B' else
                            p0['qwen9b']['release'][path.name]['oid'])
                require(expected == entry['sha256'] and path.stat().st_size == entry['bytes'], path)
                shards[str(path)] = dict(bytes=entry['bytes'], sha256=expected)
            else:
                bind(path, entry['sha256'])
    dino = models / 'grounding-dino-tiny-a2bb814d'
    for item in read(dino / 'download_manifest.json')['files']:
        path = dino / item['file']
        require(recorded[str(path)] == item['sha256'], path)
        bind(path, item['sha256'])
    pose = read(models / 'rtmw_pose_manifest.json')
    require(pose['sha256'] == recorded[pose['path']], 'pose')
    bind(Path(pose['path']), pose['sha256'])

    p1 = RUNS / 'p1_direct_20261207T142232Z_pengxingchen-91'
    for name, digest in report('paper_p1_baselines', 'seal.json').items():
        bind(p1 / name, digest)
        if 'files' in (index := read(p1 / name)):
            for rel, value in index['files'].items():
                bind(p1 / rel, value)
    for split, digest in p4['blind'].items():
        folder = Path(p4['run']) / 'blind' / split
        bind(folder / 'seal.json', digest)
        for seed, value in read(folder / 'seal.json').items():
            bind(folder / (seed + '.json'), value)
    p5 = report('paper_p5_final', 'audit.json')
    for sub, key, field in [('blind', 'prediction_seal', 'files'), ('direct', 'api_seal', 'receipts')]:
        base = Path(p5['source_run'])
        seal = base / sub / 'seal.json'
        bind(seal, p5[key])
        for rel, value in read(seal)[field].items():
            bind((base if sub == 'blind' else seal.parent) / rel, value)
    p6 = report('paper_p6_mechanisms', 'audit.json')
    base = Path(p6['source_run'])
    for rel, key in [('frames.json', 'frame_sha'), ('intervene/metrics.json', 'intervention_sha'),
                     ('live/metrics.json', 'systems_sha')]:
        bind(base / rel, p6[key])
    bind(base / 'seal.json', read(base / 'question_resume_v1/handoff.json')['run_seal_sha256'])
    for split in ('train', 'dev', 'test'):
        bind(FROZEN / (split + '.json'), p0['splits'][split]['sha256'])

    # The historical attestation covers both producers. Hash opaque bytes only.
    receipts = sorted(p for stage in ('pilot', 'production') for p in (KIMI / stage).glob('*/*.json'))
    with ThreadPoolExecutor(8) as pool:
        index = dict(zip((str(p.relative_to(KIMI)) for p in receipts), pool.map(sha, receipts)))
    digest = hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()
    require(digest == report('paper_p5_gemini_consensus', 'metrics.json')['receipts_sha256'], 'P5 receipt seal')
    # Keep individual hashes in the historical indexes, avoiding duplicate large reports.
    return dict(checked_files=len(files), file_index_sha256=hashlib.sha256(
        json.dumps(files, sort_keys=True).encode()).hexdigest(), qwen_shards_by_manifest_and_size=shards,
        historical_receipts_sha256=digest, kimi_production_files=sum(
            k.startswith('production/kimi-k2.5/') for k in index),
        checked_adapters={k: v for k, v in files.items() if '/adapter/adapter_' in k})


def partition(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['source_group']].append(r)
    families = defaultdict(list)
    for key, items in groups.items():
        require(len({i['family'] for i in items}) == 1, key)
        families[items[0]['family']].append(key)
    rng = random.Random(20260920)
    totals = [0] * 5
    assigned = {}
    for family in sorted(families):
        keys = sorted(families[family])
        rng.shuffle(keys)
        keys.sort(key=lambda k: -len(groups[k]))
        counts = [0] * 5
        for key in keys:
            f = min(range(5), key=lambda i: (counts[i], totals[i], i))
            assigned[key] = f
            counts[f] += len(groups[key])
            totals[f] += len(groups[key])
    return [dict(r, fold=assigned[r['source_group']]) for r in rows]


def folds():
    train, dev, test = [read(FROZEN / (s + '.json')) for s in ('train', 'dev', 'test')]
    require([len(train), len(dev), len(test)] == [2247, 556, 1107], 'split sizes')
    for a, b in itertools.combinations((train, dev, test), 2):
        for field in FIELDS:
            require(not {r[field] for r in a}.intersection(r[field] for r in b), field)
    rows = [dict({k: r[k] for k in FIELDS}, family=r['category'] + str(len(r['options']))) for r in train]
    require([len({r[k] for r in rows}) for k in FIELDS] == [2247, 2246, 2247], 'train identities')
    return partition(rows)


def strict_answer(gpt, kimi, options):
    attempts = [a for a in kimi['attempts'] if a['status'] == 200]
    require(all('kimi-k2.5' in a['model'].lower() for a in attempts), 'Kimi producer')
    letter = explicit_choice(attempts[0]['text'], options) if attempts else None
    require(letter == kimi['choice'], 'Kimi choice mismatch')
    if gpt['status'] != 'ok' or letter not in list('ABCD'[:len(options)]):
        return None
    answer = options[ord(letter) - 65].strip().casefold()
    if (gpt['model_output']['choice'] or '').strip().casefold() == answer:
        return answer
    return None


def bundle(rows):
    return dict(n=len(rows), families=dict(Counter(r['family'] for r in rows)),
                source_groups=len({r['source_group'] for r in rows}), records=rows)


def consensus():
    checked(COL / 'frozen_drafts.json', read(COL / 'draft_seal.json')['sha256'])
    drafts = read(COL / 'frozen_drafts.json')
    with gzip.open(COL / 'machine_private/preannotations.jsonl.gz') as stream:
        packed = [json.loads(line) for line in stream]
    reviews = {r['source_id']: r for r in packed}
    require(len(reviews) == len(packed) == len(drafts) == len({r['sha256'] for r in drafts}) == 400,
            'P5 universe')
    sets = {name: [] for name in ('body', 'screen', 'pairs')}
    for d in drafts:
        r = reviews[d['key']]
        require((r['image_sha256'], r['family']) == (d['sha256'], d['family']), d['key'])
        common = dict(source_id=d['key'], source_group=d['group'], image_sha256=d['sha256'],
                      image=d['image'], family=d['family'], **TAG)
        match = {}
        for frame in ('body', 'screen'):
            uid = hashlib.sha256((d['key'] + '|' + frame).encode()).hexdigest()[:24]
            receipt = KIMI / 'production/kimi-k2.5' / (uid + '.json')
            kimi = read(receipt)
            require((kimi['id'], kimi['image_sha256'], kimi['model']) ==
                    (uid, d['sha256'], 'kimi-k2.5'), uid)
            options = d['draft']['options'] if frame == 'body' else ['Left', 'Right']
            answer = strict_answer(r[frame], kimi, options)
            if answer:
                match[frame] = dict(id=uid, frame=frame, question=d['draft'][frame + '_question'],
                                    options=options, answer=answer, kimi_receipt_sha256=sha(receipt),
                                    gpt_receipt_sha256=r[frame]['receipt_sha256'], **common)
                sets[frame].append(match[frame])
        if len(match) == 2:
            body, screen = match['body'], match['screen']
            sets['pairs'].append(dict(**common, body_id=body['id'], screen_id=screen['id'],
                                      body_answer=body['answer'], screen_answer=screen['answer'],
                                      relation='same' if body['answer'].split()[0] == screen['answer'] else 'opposite'))
    out = {k: bundle(v) for k, v in sets.items()}
    out['pairs']['sides'] = dict(Counter(r['relation'] for r in sets['pairs']))
    return out


def main():
    require(not (REPORT / 'seal.json').exists(), 'compact seal already exists')
    run = ROOT / 'artifacts/runs' / ('v2_r0_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + socket.gethostname())
    run.mkdir(parents=True)
    assets = audit()
    training = folds()
    sets = consensus()
    protocol = dict(source_commit='bb1e354fa8843e71c691602ca72342d3d3076e20', seed=20260920,
                    collection=str(COL), kimi=str(KIMI / 'production/kimi-k2.5'), official=str(FROZEN),
                    selection='All 400 drafts. Legal explicit semantic choice agreement per frame. No quality-based subsampling.',
                    pairs='Both frames on identical image. First anatomical token determines side.',
                    folds='Sorted families and groups, seeded shuffle, descending group size, least family rows then total then fold index.',
                    **TAG, workers={p: sha(ROOT / 'scripts' / p) for p in ('v2_r0_setup.py', 'v2_r0_recount.py')})
    save(run / 'protocol.json', protocol)
    save(run / 'train_5fold.json', training)
    for name, value in sets.items():
        save(run / ('p5_cross_consensus_' + name + '.json'), value)
    save(run / 'R0_readiness.json', dict(run=str(run), assets=assets, folds=Counter(r['fold'] for r in training),
                                        counts={k: v['n'] for k, v in sets.items()}))
    save(run / 'seal.json', {p.name: sha(p) for p in sorted(run.glob('*.json'))})
    REPORT.mkdir(exist_ok=True)
    for p in run.glob('*.json'):
        require(not (REPORT / p.name).exists(), p.name)
        shutil.copyfile(p, REPORT / p.name)
    print(run)


if __name__ == '__main__':
    main()
