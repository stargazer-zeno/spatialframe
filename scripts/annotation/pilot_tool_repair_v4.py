"""Audit V3 failures and run a frozen train-only blind API-review pilot.

Usage: PYTHONPATH=src python scripts/annotation/pilot_tool_repair_v4.py
 prepare|run|report --out NEW_RUN [--env /root/nas/spatialframe/.env]
No formal labels, tools, splits or historical runners are changed. API proposals
are not independent truth and never become tool inputs or accepted annotations.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import socket

from mirrorframe.io import read_jsonl, write_json, write_jsonl, sha256
from mirrorframe.vlm_review_api import load_config, review, PROMPT

ROOT = Path('data/annotations/pipeline_1k_v1')


def prepare(out, env):
    if out.exists():
        raise ValueError('new run directory required')
    cfg = load_config(env)
    rows = read_jsonl(ROOT/'inputs.jsonl')
    obs = {r['question_id']: r['observation'] for r in read_jsonl(ROOT/'observations.jsonl')}
    failures = [dict(question_id=r['question_id'], pair_id=r['pair_id'],
                     split=r['split'], frame=r['frame'], failure=obs[r['question_id']]['failure_kind'])
                for r in rows if obs[r['question_id']]['status'] != 'ok']
    bypair = defaultdict(list)
    for r in rows:
        if r['split'] == 'train':
            bypair[r['pair_id']].append(r)
    # Quotas reflect diagnostic failure modes, never correct answers/model performance.
    rng = random.Random(20260920); selected=[]; used_groups=set(); selection=[]
    for category, count in [('query_unavailable',8),('detection_failed',8),('pose_missing',4),('ok',4)]:
        candidates = sorted(bypair)
        rng.shuffle(candidates)
        chosen=[]
        for sid in candidates:
            pair = bypair[sid]
            if pair[0]['source_group'] in used_groups:
                continue
            kinds = {obs[r['question_id']].get('failure_kind') or 'ok' for r in pair}
            if category not in kinds or (category == 'ok' and kinds != {'ok'}):
                continue
            chosen.append(sid);used_groups.add(pair[0]['source_group'])
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError('insufficient stratum '+category)
        for sid in chosen:
            selected.extend(sorted(bypair[sid], key=lambda r:r['frame']))
            selection.append(dict(pair_id=sid,category=category))
    out.mkdir(parents=True)
    write_jsonl(out/'failures.jsonl',failures)
    write_jsonl(out/'packet.jsonl',[{k:r[k] for k in ('question_id','pair_id','source_group','split','frame','image','image_sha256','question','question_version')} for r in selected])
    write_json(out/'selection.json',selection)
    (out/'prompt.txt').write_text(PROMPT)
    paths=[ROOT/'inputs.jsonl',ROOT/'supervision.jsonl',ROOT/'observations.jsonl',
           Path(__file__),Path('src/mirrorframe/vlm_review_api.py'),out/'packet.jsonl',out/'prompt.txt']
    write_json(out/'config.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),
        model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],seed=20260920,questions=48,sources=24,
        max_tokens=2200,temperature=0,timeout=cfg.get('VLM_TIMEOUT_SECONDS','60'),
        bindings={str(p.resolve()):sha256(p) for p in paths},
        scope='train-only API reviewer calibration; no V4 tool recovery yet',
        denominator=dict(Counter(r['split']+'/'+r['failure'] for r in failures))))
    write_json(out/'status.json',dict(status='prepared'))
    (out/'runner_source.py').write_bytes(Path(__file__).read_bytes())
    (out/'client_source.py').write_bytes(Path('src/mirrorframe/vlm_review_api.py').read_bytes())


def run(out, env):
    config=json.loads((out/'config.json').read_text());cfg=load_config(env)
    if json.loads((out/'status.json').read_text())['status'] != 'prepared':
        raise ValueError('no implicit resume/restart')
    for p,h in config['bindings'].items():
        if sha256(p)!=h:raise ValueError('bound input changed')
    if cfg['VLM_MODEL']!=config['model'] or cfg['VLM_BASE_URL']!=config['base_url']:
        raise ValueError('API model/endpoint changed')
    records=[]
    try:
        with (out/'raw.jsonl').open('x') as stream:
            for row in read_jsonl(out/'packet.jsonl'):
                if sha256(row['image'])!=row['image_sha256']:raise ValueError('image changed')
                rec={k:row[k] for k in ('question_id','question_version','image_sha256')}
                rec.update(review(cfg,row['image'],row['question']))
                stream.write(json.dumps(rec,ensure_ascii=False)+'\n');stream.flush();records.append(rec)
                write_json(out/'status.json',dict(status='running',pid=os.getpid(),host=socket.gethostname(),records=len(records),total=48))
                print(len(records),rec['status'],flush=True)
        write_json(out/'status.json',dict(status='complete',pid=os.getpid(),host=socket.gethostname(),records=len(records),raw_sha256=sha256(out/'raw.jsonl')))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',records=len(records),error=type(exc).__name__))
        raise


def report(out):
    config=json.loads((out/'config.json').read_text())
    for p,h in config['bindings'].items():
        if sha256(p)!=h:raise ValueError('bound input changed')
    status=json.loads((out/'status.json').read_text())
    if status['status']!='complete':raise ValueError('incomplete run')
    raw=read_jsonl(out/'raw.jsonl');packet=read_jsonl(out/'packet.jsonl')
    assert len(raw)==len(packet)==48 and sha256(out/'raw.jsonl')==status['raw_sha256']
    labels={r['question_id']:r for r in read_jsonl(ROOT/'supervision.jsonl')}
    counts=Counter();details=[];pairs=defaultdict(list)
    for r,p in zip(raw,packet):
        assert all(r[k]==p[k] for k in ('question_id','question_version','image_sha256')) and p['split']=='train'
        answer=r.get('review',{}).get('answer');gold=labels[p['question_id']]['semantic_answer']
        match=answer==gold;counts[p['frame']+'/total']+=1;counts[p['frame']+'/agreement']+=match
        counts['request/'+r['status']]+=1;counts['uncertain']+=answer=='uncertain'
        pairs[p['pair_id']].append(match)
        details.append(dict(question_id=p['question_id'],pair_id=p['pair_id'],frame=p['frame'],api_answer=answer,accepted_label=gold,agreement=match,confidence=r.get('review',{}).get('confidence'),provenance='api_model_review',evidence_verified=False))
    write_jsonl(out/'comparison.jsonl',details)
    write_json(out/'summary.json',dict(counts=dict(counts),pair_agreement=sum(all(v) for v in pairs.values()),pairs=len(pairs),
        api_seconds=sum(r['seconds'] for r in raw),reported_total_tokens=sum(r.get('raw',{}).get('usage',{}).get('total_tokens',0) or 0 for r in raw),
        billed_cost='not supplied by API; do not infer from public provider prices',
        interpretation='Agreement against accepted assisted labels, not independent accuracy; proposals not accepted; no V4 tools executed',
        raw_sha256=sha256(out/'raw.jsonl'),evidence_verified=False))
    print((out/'summary.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','report']);p.add_argument('--out',required=True);p.add_argument('--env',default='/root/nas/spatialframe/.env');a=p.parse_args()
    out=Path(a.out).resolve()
    if a.action=='prepare':prepare(out,a.env)
    elif a.action=='run':run(out,a.env)
    else:report(out)
