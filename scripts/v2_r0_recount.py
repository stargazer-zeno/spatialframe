"""Independently replay R0 from GPT/Kimi receipts and official question inventories.

Run python scripts/v2_r0_recount.py after setup. Checks row identities, pixel
history, split isolation and both seal copies. Writes independent_recount.json.
"""
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/v2_r0_readiness'


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, context):
    if not ok:
        raise ValueError(context)


def verify_p6():
    reports = ROOT / 'reports/paper_p6_mechanisms'
    base = Path(load(reports / 'audit.json')['source_run'])
    seeds = load(base / 'seal.json')['live_bindings']
    for seed in ('20261125', '20261126'):
        candidates = [p for p in (base / 'live' / seed).glob('*/seal.json') if digest(p) == seeds[seed]]
        check(len(candidates) == 1, seed)
        seal = candidates[0]
        for file, key in [('measurements.jsonl', 'rows'), ('binding.json', 'binding')]:
            check(digest(seal.parent / file) == load(seal)[key], file)
    count = 0
    for segment in load(reports / 'segments.json'):
        folder = base / segment['source']
        for file, key in [('measurements.jsonl', 'rows'), ('binding.json', 'binding')]:
            check(digest(folder / file) == segment[key], file)
        for rel, expected in segment['http_sha256'].items():
            check(digest(folder / rel) == expected, rel)
            count += 1
    return count


def recount():
    protocol = load(REPORT / 'protocol.json')
    col = Path(protocol['collection'])
    folder = Path(protocol['kimi'])
    run = Path(load(REPORT / 'R0_readiness.json')['run'])
    check(digest(run / 'seal.json') == digest(REPORT / 'seal.json'), 'seal copy')
    for name, expected in load(run / 'seal.json').items():
        check(digest(REPORT / name) == digest(run / name) == expected, name)
    training = load(REPORT / 'train_5fold.json')
    splits = {k: load(Path(protocol['official']) / (k + '.json')) for k in ('train', 'dev', 'test')}
    fields = ('id', 'image_sha256', 'source_group')
    official = {tuple(r[k] for k in fields) + (r['category'] + str(len(r['options'])),) for r in splits['train']}
    check(len(training) == len(official) == 2247 and official ==
          {tuple(r[k] for k in (*fields, 'family')) for r in training}, 'official train')
    pools = {str(i): [r for r in training if r['fold'] == i] for i in range(5)}
    check(sum(map(len, pools.values())) == len(training), 'fold domain')
    pools.update(dev=splits['dev'], test=splits['test'])
    overlaps = {}
    for a, b in itertools.combinations(pools, 2):
        overlap = {k: len({r[k] for r in pools[a]} & {r[k] for r in pools[b]}) for k in fields}
        check(not any(overlap.values()), (a, b, overlap))
        overlaps[a + '/' + b] = overlap

    sets = {f: load(REPORT / ('p5_cross_consensus_' + f + '.json')) for f in ('body', 'screen', 'pairs')}
    expected = {f: {} for f in sets}
    history = load(col / 'history.json')['fingerprints']
    check(len(history) == 5853, 'history size')
    previous = [(int(a, 16), int(b, 16)) for a, b in history.values()]
    seals = load(col / 'review_seal.json')['receipts']
    drafts = load(col / 'frozen_drafts.json')
    for r in drafts:
        key = r['key']
        meta = load(col / 'download' / (key + '.json'))
        check(digest(col / r['image']) == meta['sha256'] == r['sha256'], key)
        check(not {r['sha256'], meta['received_sha256']}.intersection(history), key)
        a, b = (int(x, 16) for x in meta['fingerprint'])
        check(all(min((a ^ x).bit_count(), (b ^ x).bit_count(), (a ^ y).bit_count(),
                      (b ^ y).bit_count()) > 8 for x, y in previous), ('near duplicate', key))
        votes = {}
        for frame in ('body', 'screen'):
            uid = hashlib.sha256(f'{key}|{frame}'.encode()).hexdigest()[:24]
            raw = col / 'machine_private' / frame / (key + '.json')
            check(digest(raw) == seals[f'{frame}/{key}'], key)
            g = load(raw)
            binding = g['binding']
            check((binding['model'], binding['phase'], binding['image_sha256']) ==
                  ('gpt-4.1', frame, r['sha256']), uid)
            receipt = folder / (uid + '.json')
            k = load(receipt)
            check((k['model'], k['id'], k['image_sha256']) == ('kimi-k2.5', uid, r['sha256']), uid)
            opts = r['draft']['options'] if frame == 'body' else ['Left', 'Right']
            options = dict(zip('ABCD', (x.casefold() for x in opts)))
            if g['status'] != 'ok' or k['choice'] not in options:
                continue
            check(any('gpt-4.1' in str(a.get('actual_model')) for a in g['attempts']), uid)
            answer = g['review']['choice'].strip().casefold()
            if answer == options[k['choice']]:
                votes[frame] = answer
                expected[frame][key] = (uid, answer, r['sha256'], r['group'], r['family'],
                                        digest(raw), digest(receipt))
        if len(votes) == 2:
            side = 'same' if votes['screen'] in votes['body'].split() else 'opposite'
            expected['pairs'][key] = (votes['body'], votes['screen'], side, r['sha256'])
    counts = {}
    for frame, data in sets.items():
        keys = (('body_answer', 'screen_answer', 'relation', 'image_sha256') if frame == 'pairs' else
                ('id', 'answer', 'image_sha256', 'source_group', 'family', 'gpt_receipt_sha256', 'kimi_receipt_sha256'))
        actual = {r['source_id']: tuple(r[k] for k in keys) for r in data['records']}
        check(actual == expected[frame] and len(actual) == data['n'] == len(data['records']), frame)
        check(all(r['human_review'] is None and r['evidence_verified'] is False and
                  r['label_provenance'] == 'gpt41_kimi_k25_strict_consensus_zero_gemini'
                  for r in data['records']), frame)
        counts[frame] = len(actual)
    return dict(p6_segment_receipts_verified=verify_p6(), seal_sha256=digest(REPORT / 'seal.json'), counts=counts, split_overlap=overlaps,
                folds={k: dict(Counter(r['family'] for r in pools[k])) for k in list(pools)[:5]},
                historical_images=len(history), checked_candidate_images=len(drafts),
                overlap_sha256=0, overlap_perceptual_distance_at_most_8=0, run=str(run))


if __name__ == '__main__':
    result = recount()
    encoded = json.dumps(result, indent=2, sort_keys=True) + '\n'
    for dest in (REPORT, Path(result['run'])):
        out = dest / 'independent_recount.json'
        check(not out.exists() or out.read_text() == encoded, out)
        if not out.exists():
            out.write_text(encoded)
    print(result['counts'])
