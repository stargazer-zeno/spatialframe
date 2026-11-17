"""Prepare only frozen missing human observations, without retrying old failures.

Usage: --queue-dir DIR --template PRIOR_HUMAN_RUN --out NEW_RUN.
Inputs are public missing-question packets and a verified prior resource config.
Outputs match prepare_full_human_tool_repairs.candidates and the API runner;
no API, GPU, labels, or historical writes occur during this preparation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import socket
from mirrorframe.io import read_jsonl, sha256
from mirrorframe.pipeline_full import atom, jsonl, now


def validate_rows(rows, inputs, missing):
    """Require exact public identity and the complete frozen missing-only set."""
    allowed = {'id','question_id','pair_id','image','image_sha256','question','options',
               'category','part','width','height','route','prior_status','reason','evidence_verified'}
    assert len(rows) == len({r['id'] for r in rows})
    assert {r['id'] for r in rows} == set(missing)
    for r in rows:
        assert set(r) <= allowed and r['id'] == r['question_id']
        q = inputs[r['id']]
        assert all(r[k] == q[k] for k in ('question','image','image_sha256','pair_id'))
        assert r['category'] == 'human' and r['prior_status'] == 'not_run'
        assert r['route'] == ('face_pixel_api' if q.get('part') == 'head' else 'limb_v3')
        assert r['options'] == [] and r['evidence_verified'] is False


def prepare(queue_dir, template, out):
    queue_dir, template, out = map(lambda p: Path(p).resolve(), (queue_dir, template, out))
    assert not out.exists()
    plan = json.loads((queue_dir/'plan.json').read_text())
    assert sha256(queue_dir/'queue.jsonl') == plan['queue_sha256']
    for p,h in plan['snapshot_bindings'].items(): assert sha256(p) == h
    for p,h in plan['excluded_pending_queue_bindings'].items(): assert sha256(p) == h
    snapshot = Path(next(p for p in plan['snapshot_bindings'] if p.endswith('/summary.json'))).parent
    rows = read_jsonl(queue_dir/'queue.jsonl')
    inputs = {r['question_id']:r for r in read_jsonl(snapshot/'inputs_provisional.jsonl')}
    missing = {r['question_id']:r for r in read_jsonl(snapshot/'tools_required.jsonl')}
    validate_rows(rows, inputs, missing)
    assert len(rows) == plan['queue_count']
    cfg = json.loads((template/'config.json').read_text())
    assert sha256(Path(cfg['base'])/'config.json') == cfg['base_config_sha256']
    for p,h in cfg['code_bindings'].items(): assert sha256(p) == h
    bindings = dict(cfg['code_bindings']); bindings[str(Path(__file__).resolve())] = sha256(__file__)
    out.mkdir(); jsonl(out/'queue.jsonl', rows)
    atom(out/'config.json', dict(created=now(),host=socket.gethostname(),base=cfg['base'],
        base_config_sha256=cfg['base_config_sha256'],preview=str(snapshot),
        preview_bindings=plan['snapshot_bindings'],queue_sha256=sha256(out/'queue.jsonl'),
        code_bindings=bindings,resources=cfg['resources'],routes=Counter(r['route'] for r in rows),
        queue_plan=str(queue_dir/'plan.json'),queue_plan_sha256=sha256(queue_dir/'plan.json'),
        resource_template=str(template),resource_template_sha256=sha256(template/'config.json'),
        missing_only=True,no_api_calls=True,training=False))
    (out/'prepare_missing_human_tools.py.snapshot').write_bytes(Path(__file__).read_bytes())
    print(out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('queue-dir','template','out'): p.add_argument('--'+name, required=True)
    a = p.parse_args(); prepare(a.queue_dir, a.template, a.out)
