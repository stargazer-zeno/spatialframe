"""Prepare all missing official-train reviews and process them after v3; run with --help."""
import argparse
import csv
import json
import fcntl
import tempfile
from collections import Counter
from pathlib import Path

import extend_official_pool as prior
from native_official import A, OFF, ROOT, digest, rows, write
from mirrorframe.pipeline_full import atom, sha256

V3=A/'native_official_v3'
OLD_RUN=ROOT/'artifacts/runs/20261119T082415Z_pengxingchen-91_native_original_relabel_v3'


def prepare(dest):
    ledger={r['id']:r for r in rows(V3/'official_train_ledger.jsonl')}
    reviewed={r['id'] for r in rows(V3/'sources.jsonl') if r['split']=='train' and r.get('annotation_question') and r.get('reviewed_answer')}
    pending={r['id'] for r in rows(V3/'relabel_queue.jsonl')}
    dec={r['image']:r for r in csv.DictReader((ROOT/'data/mirrorqa_dedup_v1/dedup_decisions.csv').read_text().splitlines())}
    source=OFF/'vqa_files/train.jsonl'
    assert sha256(source)==json.loads((ROOT/'data/mirrorqa_dedup_v1/build_summary.json').read_text())['source_jsonl_sha256']['train']
    queue=[]; coverage=[]
    for r in rows(source):
        name=r['image']; k=digest(name.encode())[:20]; d=dec[name]; why=ledger[k]['reason']
        stage='reviewed_native' if k in reviewed else 'running_v3' if k in pending else 'additional_review'
        coverage.append(dict(id=k,annotation_lane=stage,train_disposition=why))
        if stage=='additional_review':
            queue.append(dict(id=k,question=r['question'],options=r['options'],image=str(OFF/'images'/name),image_sha256=d['sha256'],category='human' if d['family']=='human2' else 'animal'))
    assert len(set(ledger))==len({r['id'] for r in coverage})==3880
    assert len(queue)==2281 and len(reviewed)==1153 and len(pending)==446 and not reviewed&pending
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)/'data';out.mkdir()
        write(out/'relabel_queue.jsonl',queue);write(out/'coverage.jsonl',coverage)
        atom(out/'manifest.json',dict(official_train_sha256=sha256(source),outputs={f.name:sha256(f) for f in out.iterdir()},lanes=dict(Counter(r['annotation_lane'] for r in coverage))))
        out.rename(dest)


def follow(dest,run):
    status=OLD_RUN/'status.json'
    def state():return json.loads(status.read_text())['state']
    if state()=='running':
        atom(run/'handoff.json',dict(state='waiting_for_v3'))
        with (OLD_RUN/'controller.lock').open('r') as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
    if state()!='complete':
        atom(run/'handoff.json',dict(state='blocked_prior_run'));return
    atom(run/'handoff.json',dict(state='processing'))
    prior.relabel(dest,run)
    report(dest,run)


def report(dest,run):
    dispositions=[]
    for r in rows(dest/'coverage.jsonl'):
        lane=r['annotation_lane']
        if lane=='reviewed_native':decision='existing_review'
        else:
            item=(OLD_RUN if lane=='running_v3' else run)/'items'/r['id']
            ann=item/'annotation.json'
            if not ann.exists():decision='pending'
            elif json.loads(ann.read_text())['status']=='provisional':decision='machine_agreement_pending_acceptance'
            elif any(json.loads(f.read_text()).get('status')!='ok' for f in item.glob('*.json') if f.stem in ('label','verify','resolve')):decision='technical_error_pending'
            else:decision='unresolved_after_review'
        dispositions.append(dict(**r,annotation_outcome=decision))
    from mirrorframe.pipeline_full import jsonl
    jsonl(run/'outcomes.jsonl',dispositions)
    atom(run/'outcome_counts.json',dict(Counter(r['annotation_outcome'] for r in dispositions)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','follow','report']);p.add_argument('dest',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.stage=='prepare':prepare(a.dest)
    elif a.stage=='follow':follow(a.dest,a.run)
    else:report(a.dest,a.run)
