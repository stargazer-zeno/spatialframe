"""Accept a bound, label-only human adjudication and rescore unchanged predictions.

Usage: python -m mirrorframe.adjudication --submission JSON --out NEW_DATA --results NEW_RESULTS.
Inputs the original accepted pairs, signed-by-provenance form packet and human
export. Outputs a versioned derivative and recomputed historical pose metrics.
Geometry edits are deliberately rejected here: they require new model inputs.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

from .io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from .paired_diagnostic import DATA, IMAGES, select
from .pose_diagnostic import GROUPS, prompt
from .pose_report import calculate

FORM = Path('artifacts/pose_adjudication_v1/manifest.json')


def validate_submission(submission, rows, form):
    if submission.get('schema') != 'pose_adjudication_submission_v1':
        raise ValueError('wrong schema')
    for a, b in [('packet_id', 'packet_id'), ('source_data_sha256', 'data_sha256'),
                 ('source_review_sha256', 'review_sha256')]:
        if submission.get(a) != form[b]:
            raise ValueError('submission source mismatch: '+a)
    if not submission.get('reviewer_id') or not submission.get('exported_at'):
        raise ValueError('missing reviewer or export time')
    decisions = submission.get('decisions', [])
    ids = [d.get('sample_id') for d in decisions]
    if len(ids) != len(set(ids)) or set(ids) != set(form['sample_ids']):
        raise ValueError('duplicate or mismatched cases')
    indexed = {r['sample_id']: r for r in rows}
    for d in decisions:
        r = indexed[d['sample_id']]
        if (d.get('status') != 'adjudicated' or d.get('confirmed') is not True
                or not d.get('confirmed_at') or not d.get('notes', '').strip()
                or d.get('endpoint_conflict_remaining') is not False):
            raise ValueError('unconfirmed or unresolved adjudication')
        if d.get('body_answer') not in ('left', 'right') or r['frame'] != 'body':
            raise ValueError('invalid body answer')
        if d.get('pair_id') != r['pair_id'] or d.get('original_answer') != r['semantic_answer']:
            raise ValueError('original identity mismatch')
        if d.get('original_image_sha256') != sha256(safe_image(IMAGES, r['image'])):
            raise ValueError('image changed')
        if d.get('target_decision') != 'keep' or d.get('keypoint_decision') != 'keep':
            raise ValueError('geometry adjudication needs a new input protocol')
        for key in ('target_box', 'owner_box', 'keypoints'):
            if d.get(key) != r[key]:
                raise ValueError('input geometry changed: '+key)
        if d.get('target_description') != r['human_review']['confirmed_fields']['target_description']:
            raise ValueError('target description changed')
        box = d['target_box']
        inside = [k for k, p in d['keypoints'].items() if k.endswith('_ankle') and p is not None
                  and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]]
        if len(inside) == 1 and not inside[0].startswith(d['body_answer']+'_'):
            raise ValueError('endpoint conflict remains')
    return decisions


def accept(submission_path, output, results):
    submission_path, output, results = map(Path, (submission_path, output, results))
    if output.exists() or results.exists():
        raise FileExistsError('never overwrite a prior adjudication')
    form = json.loads(FORM.read_text())
    if sha256(DATA) != form['data_sha256']:
        raise ValueError('base dataset changed')
    submission = json.loads(submission_path.read_text())
    before = read_jsonl(DATA)
    decisions = validate_submission(submission, before, form)
    by_pair = {d['pair_id']: d for d in decisions}
    after = copy.deepcopy(before)
    digest = sha256(submission_path)
    for r in after:
        if r['pair_id'] not in by_pair:
            continue
        d = by_pair[r['pair_id']]
        if r['frame'] == 'body':
            r['semantic_answer'] = d['body_answer']
        r['body_identity'] = d['body_answer']
        r['adjudication'] = dict(schema=submission['schema'], submission_sha256=digest,
            reviewer_id=submission['reviewer_id'], confirmed_at=d['confirmed_at'],
            previous_body_identity=d['original_answer'], body_identity=d['body_answer'],
            notes=d['notes'], supersedes='body identity only; original human_review retained as history')
        r['evidence_verified'] = False
    indexed = {r['sample_id']: r for r in after}
    for r in before:
        for g in GROUPS:
            if prompt(r, g) != prompt(indexed[r['sample_id']], g):
                raise ValueError('model text changed')
        for k in ('image','question','target_box','owner_box','keypoints','split','source_group'):
            if r[k] != indexed[r['sample_id']][k]:
                raise ValueError('model image/geometry or split changed')
    output.mkdir(parents=True)
    archive = Path('data/annotations/submissions/pose_adjudication_v1')
    archive.mkdir(parents=True, exist_ok=True)
    saved = archive/(digest+'.json')
    if saved.exists() and sha256(saved) != digest:
        raise ValueError('archive collision')
    if not saved.exists():
        shutil.copyfile(submission_path, saved)
    write_jsonl(output/'pairs.jsonl', after)
    write_json(output/'accepted_adjudication.json', submission)
    write_json(output/'manifest.json', dict(parent=str(DATA), parent_sha256=sha256(DATA),
        submission_original_path=str(submission_path), raw_submission_archive=str(saved),
        submission_sha256=digest, form_sha256=sha256(FORM),
        pairs=92, questions=len(after), corrected_body_ids=[d['sample_id'] for d in decisions],
        input_changes=False, geometry_changes=False, evidence_verified=False,
        artifact_sha256={str(output/'pairs.jsonl'):sha256(output/'pairs.jsonl'),
                         str(output/'accepted_adjudication.json'):sha256(output/'accepted_adjudication.json')}))
    results.mkdir(parents=True)
    records = {g:read_jsonl(Path('artifacts/pose_diagnostic_v1/results')/f'dev_{g}.jsonl') for g in GROUPS}
    metrics, _ = calculate(select(after, 'dev'), records)
    write_json(results/'metrics.json', metrics)
    write_json(results/'rescore_index.json', dict(data=str(output/'pairs.jsonl'),
        data_sha256=sha256(output/'pairs.jsonl'), input_equality_checked_questions=len(before),
        inference_rerun=False, reason='Human corrected two body labels only; all prompts and image geometry unchanged',
        raw_files={str(Path('artifacts/pose_diagnostic_v1/results')/f'dev_{g}.jsonl'):
                   sha256(Path('artifacts/pose_diagnostic_v1/results')/f'dev_{g}.jsonl') for g in GROUPS}))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--results', required=True)
    args = parser.parse_args()
    metrics = accept(args.submission, args.out, args.results)
    print(json.dumps({g:dict(correct=round(m['accuracy']*64),pairs=round(m['pair_accuracy']*32))
                      for g,m in metrics['groups'].items()},indent=2))
