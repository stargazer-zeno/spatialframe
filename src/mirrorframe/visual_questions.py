"""Freeze formal paired questions separately from labels and review geometry.

Usage: python -m mirrorframe.visual_questions. Reads preserved accepted and
pending packets; writes versioned question inputs, audit provenance, labels,
review geometry and a fixed new-train smoke selection. No acceptance is inferred.
Runtime consumers use only runtime_input(), never the supervision records.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .io import read_jsonl, write_json, write_jsonl, sha256
from .query_repair_v3 import adapt

ROOT = Path('data/annotations/visual_questions_v2')
ART = Path('artifacts/visual_questions_v2')
OLD = Path('data/annotations/assisted_reviewed_v3')
PREP = Path('data/annotations/visual_assistance_prep_v1')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def runtime_input(row):
    """The only locator arguments: image pixels are loaded by the caller."""
    return {'image': row['image'], 'question': row['question']}


def question_key(row):
    return digest({k: row[k] for k in ('image_sha256', 'question', 'frame')})


def backend_identity():
    mapping = json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    files = ('fixed_tools.py', 'query_repair_v3.py', 'visual_assistance.py')
    return dict(version='formal_question_observations_v2',
                source_sha256={n: sha256(Path(__file__).with_name(n)) for n in files},
                resource_mapping_sha256=sha256('artifacts/visual_assistance_prep_v1/resource_map.json'),
                grounding=mapping['grounding'], pose=mapping['pose'],
                device='cpu', query_equivalence='Exact full adapt() result equality',
                render_prompt_sha256=sha256(Path(__file__).with_name('visual_prep_smoke.py')))


def execution_key(row, backend):
    # AutomaticLocatorV3 uses only adapt(question) after entering __call__.
    # Preserve the complete trace, including warnings, when sharing executions.
    return digest(dict(image_sha256=row['image_sha256'],
                       query_trace=adapt(row['question']), backend=backend))


def validate(rows):
    pairs = defaultdict(list)
    for r in rows:
        if set(r) != {'question_id', 'pair_id', 'source_group', 'image', 'image_sha256',
                      'question', 'frame', 'split', 'part', 'question_version', 'accepted'}:
            raise ValueError('unexpected input fields')
        if r['question_version'] != question_key(r):
            raise ValueError('question identity mismatch')
        if type(r['accepted']) is not bool or r['split'] not in (
                'old_train','new_train','calibration','old_dev','new_eval'):
            raise ValueError('invalid acceptance or split')
        pairs[r['pair_id']].append(r)
    if len({r['question_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate question')
    for pair in pairs.values():
        if len(pair) != 2 or {r['frame'] for r in pair} != {'body', 'screen'}:
            raise ValueError('incomplete pair')
        for field in ('image_sha256', 'image', 'source_group', 'split', 'accepted'):
            if len({r[field] for r in pair}) != 1:
                raise ValueError('pair disagreement: ' + field)
    sources = defaultdict(set)
    for r in rows:
        sources[r['source_group']].add(r['pair_id'])
    if any(len(x) != 1 for x in sources.values()):
        raise ValueError('source overlap')


def prepare():
    if ROOT.exists():
        raise FileExistsError('preserve frozen question version')
    files = [OLD/'pairs.jsonl', OLD/'reserve_pairs.jsonl', PREP/'pending_packet.jsonl',
             PREP/'supervision.jsonl', PREP/'delivery_spotcheck_plan.json',
             Path('data/mirrorqa_dedup_v1/vqa_files/all.jsonl')]
    source_hashes = {str(p): sha256(p) for p in files}
    english = {r['image']: r['question'] for r in read_jsonl(files[-1])}
    rows, labels, geometry, provenance = [], [], [], []

    def add(pair_id, source_group, image, question, frame, split, accepted, answer, origin, reviewed):
        image_path = Path('data/mirrorqa_dedup_v1/images')/image
        row = dict(question_id=pair_id+'_'+frame, pair_id=pair_id, source_group=source_group,
                   image=str(image_path), image_sha256=sha256(image_path), question=question,
                   frame=frame, split=split,
                   part='upper' if 'upper' in image else 'lower', accepted=accepted)
        row['question_version'] = question_key(row)
        rows.append(row)
        labels.append(dict(question_id=row['question_id'], question_version=row['question_version'],
                           semantic_answer=answer, accepted=accepted,
                           label_origin=origin, evidence_verified=False))
        provenance.append(dict(question_id=row['question_id'], original_english_question=english.get(image),
                               question_source=origin, source_hashes=source_hashes,
                               original_question_used_as_tool_input=False))
        if frame == 'body':
            geometry.append(dict(pair_id=pair_id, geometry=reviewed,
                                 human_review=None if not accepted else reviewed.get('human_review'),
                                 accepted=accepted, evidence_verified=False))

    for filename in ('pairs.jsonl', 'reserve_pairs.jsonl'):
        for r in read_jsonl(OLD/filename):
            split = 'old_train' if r['split'] == 'train' and filename == 'pairs.jsonl' else (
                'calibration' if r['split'] == 'train' else 'old_dev')
            add(r['pair_id'], r['source_group'], r['image'], r['question'], r['frame'],
                split, True, r['semantic_answer'], str(OLD/filename), r)
    supervision = {r['sample_id']: r for r in read_jsonl(PREP/'supervision.jsonl')}
    for r in read_jsonl(PREP/'pending_packet.jsonl'):
        if not r['valid_pending_pair']:
            continue
        s = supervision[r['sample_id']]
        for frame in ('body', 'screen'):
            add(r['sample_id'], r['source_group'], r['image'], s['pair_questions'][frame],
                frame, 'new_train' if r['destination'] == 'train' else 'new_eval',
                False, s[frame+'_answer'], str(PREP/'supervision.jsonl')+'#pair_questions',
                r['reviewed_geometry'])
    validate(rows)
    counts = dict(Counter(r['split'] for r in rows))
    if counts != dict(old_train=640, calibration=106, old_dev=200, new_train=640, new_eval=184):
        raise ValueError(counts)
    # Frozen first four per limb, plus first two rejected-query sources, without answers.
    body = [r for r in rows if r['split'] == 'new_train' and r['frame'] == 'body']
    smoke = [r['pair_id'] for part in ('upper', 'lower') for r in
             [x for x in body if x['part'] == part][:4]]
    smoke += [r['pair_id'] for r in body if r['pair_id'] not in smoke and
              adapt(r['question'])['status'] != 'ok'][:2]
    for name, content in [('inputs.jsonl', rows), ('supervision.jsonl', labels),
                          ('review_geometry.jsonl', geometry), ('question_provenance.jsonl', provenance)]:
        write_jsonl(ROOT/name, content)
    write_json(ROOT/'spotcheck_plan.json', json.loads((PREP/'delivery_spotcheck_plan.json').read_text()))
    write_json(ROOT/'manifest.json', dict(version='visual_questions_v2', status='pending_new_acceptance',
        counts=counts, source_hashes=source_hashes, artifacts={p.name: sha256(p) for p in ROOT.iterdir()},
        backend=backend_identity(), seed=20260920, smoke_pair_ids=smoke,
        smoke_selection='First four per limb, then first two query-unavailable new-train sources; no answers inspected',
        new_eval_target_pairs=92, human_receipts=0, accepted_new=0, evidence_verified=False))
    print('Frozen formal questions:', counts, 'smoke sources:', len(smoke), flush=True)


def load(root=ROOT):
    root = Path(root)
    p = json.loads((root/'manifest.json').read_text())
    for name, expected in p['artifacts'].items():
        if sha256(root/name) != expected:
            raise ValueError('changed frozen artifact '+name)
    if p['backend'] != backend_identity():
        raise ValueError('backend changed; new version required')
    rows = read_jsonl(root/'inputs.jsonl')
    validate(rows)
    return p, rows


if __name__ == '__main__':
    prepare()
