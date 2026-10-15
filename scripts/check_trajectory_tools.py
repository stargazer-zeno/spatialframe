"""Audit and compact complete main-train real tool records before SFT.

Usage: conda run -n spatialframe python scripts/check_trajectory_tools.py.
Inputs frozen answer-free requests and a complete tool run; outputs immutable
compact raw/config/status and audit JSON. Checks consistency, not semantic truth.
"""
from collections import Counter
import json
import math
from pathlib import Path
import shutil

from mirrorframe.io import read_jsonl, sha256, write_json
from mirrorframe.trajectory_tools import ROOT, verify


def check_record(row, item):
    """Check recorded calls, observations and file identities without gold."""
    if row['sample_id'] != item['sample_id'] or row['image_sha256'] != item['image_sha256']:
        raise ValueError('request identity mismatch')
    if row['is_gold'] is not False or row['evidence_verified'] is not False:
        raise ValueError('invalid evidence provenance')
    calls = row['calls']
    names = ['locate_owner', 'locate_target', 'pose_anchors']
    if row['tool_calls'] != len(calls) or len(calls) > 3:
        raise ValueError('call count mismatch')
    for i, call in enumerate(calls):
        if call['tool'] != names[i] or call['status'] not in ('ok', 'error'):
            raise ValueError('invalid call sequence/status')
        if call['status'] == 'error' and i != len(calls)-1:
            raise ValueError('calls continued after failure')
        if not math.isfinite(call['seconds']) or call['seconds'] < 0:
            raise ValueError('invalid call time')
    elapsed = row['elapsed_seconds']
    if not math.isfinite(elapsed) or elapsed < 0 or elapsed + 1e-6 < sum(c['seconds'] for c in calls):
        raise ValueError('invalid total time')
    for kind in ('view', 'crop'):
        if sha256(row[kind+'_path']) != row[kind+'_sha256']:
            raise ValueError('render hash mismatch')
    if row['status'] == 'unavailable':
        if row['observations'] or not row.get('error'):
            raise ValueError('invalid failure observation')
        if row['crop_metadata'] is not None:
            raise ValueError('invalid failure crop')
        for kind in ('view', 'crop'):
            if Path(row[kind+'_path']).resolve() != Path(item['image']).resolve() or row[kind+'_sha256'] != item['image_sha256']:
                raise ValueError('failure did not fall back to original')
    elif row['status'] == 'ok':
        if len(calls) != 3 or any(c['status'] != 'ok' for c in calls):
            raise ValueError('successful observation without complete calls')
        obs = row['observations']
        if set(obs) != {'target_box', 'subject_box', 'anonymous_anchors'}:
            raise ValueError('observation whitelist violation')
        expected = dict(target_box=row['selected_target']['box'], subject_box=row['selected_owner']['box'],
                        anonymous_anchors=[a['position'] for a in calls[2]['anchors']])
        if obs != expected or len(obs['anonymous_anchors']) != 2:
            raise ValueError('observations differ from actual calls')
        from PIL import Image
        with Image.open(item['image']) as image: width, height = image.size
        for name in ('target_box', 'subject_box'):
            box = obs[name]
            if len(box) != 4 or not all(math.isfinite(x) for x in box) or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                raise ValueError('invalid box geometry')
        for point in obs['anonymous_anchors']:
            if len(point) != 2 or not all(math.isfinite(x) for x in point) or not (0 <= point[0] <= width and 0 <= point[1] <= height):
                raise ValueError('invalid anchor geometry')
    else:
        raise ValueError('invalid tool status')


def main():
    protocol = verify()
    index = json.loads((ROOT/'tools_execution.json').read_text())
    if index['status'] != 'complete':
        raise ValueError('complete tool run required; preserve active/partial run')
    run = Path(index['path'])
    status = json.loads((run/'status.json').read_text())
    if status != index or sha256(run/'tools.jsonl') != index['tools_sha256']:
        raise ValueError('run status/raw mismatch')
    config = json.loads((run/'config.json').read_text())
    if config['protocol_sha256'] != sha256(ROOT/'tool_protocol.json'):
        raise ValueError('protocol mismatch')
    for name, digest in config['provenance']['source_sha256'].items():
        if sha256(run/'source_snapshot'/name) != digest:
            raise ValueError('source snapshot mismatch')
    for name, digest in protocol['source_sha256'].items():
        if sha256(run/'source_snapshot'/(name+'.py')) != digest:
            raise ValueError('snapshot differs from frozen tool source')
    items = json.loads((ROOT/'train_inputs.json').read_text())
    rows = read_jsonl(run/'tools.jsonl')
    if len(rows) != protocol['questions'] or [r['sample_id'] for r in rows] != [i['sample_id'] for i in items]:
        raise ValueError('coverage/order mismatch')
    for row, item in zip(rows, items): check_record(row, item)
    counts = dict(Counter(r['status'] for r in rows))
    if index['records'] != len(rows) or index['counts'] != counts:
        raise ValueError('status counts mismatch')
    out = ROOT/'tools_verified'
    out.mkdir(exist_ok=False)
    for name in ('tools.jsonl', 'config.json', 'status.json'):
        shutil.copyfile(run/name, out/name)
    result = dict(status='passed', run=str(run), records=len(rows), counts=counts,
                  backend_calls=sum(r['tool_calls'] for r in rows),
                  elapsed_seconds=sum(r['elapsed_seconds'] for r in rows),
                  artifact_sha256={n: sha256(out/n) for n in ('tools.jsonl', 'config.json', 'status.json')},
                  source_snapshot_verified=True, request_and_render_identity_verified=True,
                  evidence_verified=False, scope='Consistency and completeness audit; not independent geometry or anatomical identity evidence.')
    write_json(out/'audit.json', result)
    print(json.dumps(result))


if __name__ == '__main__': main()
