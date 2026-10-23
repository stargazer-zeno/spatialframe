"""Accept the frozen visual batch from an explicit aggregate user confirmation.

Usage: PYTHONPATH=src python scripts/accept_visual_batch_confirmation.py.
Input: immutable v2 questions, observations and the recorded user statement.
Output: additive accepted revision and matching observation mapping; no invented
item-level receipts, new labels, model inputs or detector executions.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from mirrorframe.io import read_jsonl, write_json, write_jsonl, sha256
from mirrorframe.visual_questions import ROOT, ART, load, validate

DEST = ROOT / 'revisions/user_confirmed_20261023'
STATEMENT = '人工已经核查完毕，数据确认无误，帮我更新数据。'


def main():
    parent, rows = load(ROOT)
    if DEST.exists():
        raise FileExistsError('Preserve the existing accepted revision')
    art = ART / 'revisions' / DEST.name
    DEST.mkdir(parents=True)
    art.mkdir(parents=True)
    confirmation = dict(kind='explicit_user_batch_confirmation',
        statement=STATEMENT, user_message_date='2026-10-23', timezone='Asia/Shanghai',
        scope='Frozen pending new_train320 and new_eval92; labels confirmed unchanged',
        source='User message in active project conversation',
        reviewer='project_user', individual_review_receipts_supplied=False,
        per_item_check_status='Not individually enumerated in the user confirmation',
        exact_review_time=None, parent_manifest_sha256=sha256(ROOT/'manifest.json'),
        spotcheck_plan_sha256=sha256(ROOT/'spotcheck_plan.json'), evidence_verified=False)
    write_json(DEST/'user_confirmation.json', confirmation)
    accepted = deepcopy(rows)
    for row in accepted:
        row['accepted'] = True
    validate(accepted)
    write_jsonl(DEST/'inputs.jsonl', accepted)
    for name in ('supervision.jsonl', 'review_geometry.jsonl'):
        values=read_jsonl(ROOT/name)
        for row in values:
            if row['accepted'] is False:
                row['accepted']=True
                row['acceptance_basis']='explicit_user_batch_confirmation'
                row['confirmation_file']=str(DEST/'user_confirmation.json')
                row['human_review']=None
        write_jsonl(DEST/name, values)
    for name in ('question_provenance.jsonl','spotcheck_plan.json'):
        (DEST/name).write_bytes((ROOT/name).read_bytes())
    states=[]
    for group in json.loads((ROOT/'spotcheck_plan.json').read_text())['groups']:
        for sid in group['members']:
            states.append(dict(pair_id=sid,group=group['group'],accepted=True,
                acceptance_basis='explicit_user_batch_confirmation',
                human_checked_individual=None,individual_receipt=None,
                evidence_verified=False))
    write_jsonl(DEST/'group_states.jsonl',states)
    current={r['question_id']:r for r in accepted}
    views=read_jsonl(ART/'all_question_views.jsonl')
    for row in views:
        assert row['question_version']==current[row['question_id']]['question_version']
        row['accepted']=True
    write_jsonl(art/'all_question_views.jsonl',views)
    (art/'smoke_question_views.jsonl').write_bytes((ART/'smoke_question_views.jsonl').read_bytes())
    manifest=dict(parent,version='visual_questions_v2_user_confirmed_20261023',
        status='accepted_by_explicit_user_batch_confirmation',parent=str(ROOT),
        parent_sha256=sha256(ROOT/'manifest.json'),accepted_new=412,
        human_receipts=0,user_confirmation=True,
        per_item_human_review='unspecified; aggregate user confirmation preserved',
        artifacts={p.name:sha256(p) for p in DEST.iterdir()},evidence_verified=False)
    write_json(DEST/'manifest.json',manifest)
    write_json(art/'acceptance_audit.json',dict(
        status='passed',counts=dict(Counter(r['split'] for r in accepted)),
        accepted_train_sources=len({r['pair_id'] for r in accepted if r['split'] in ('old_train','new_train')}),
        accepted_new_eval_sources=92,question_versions_unchanged=True,
        labels_unchanged=True,no_new_tool_calls=True,
        human_confirmation_sha256=sha256(DEST/'user_confirmation.json'),
        observations_sha256=sha256(art/'all_question_views.jsonl'),evidence_verified=False))
    print(DEST)


if __name__=='__main__':
    main()
