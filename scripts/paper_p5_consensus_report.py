"""Recount sealed machine annotations and export a public table and an adjudication queue.

Run with the finished Gemini/Kimi run and an unused report directory from the repo root.
Validates frozen question/pixel alignment, raw answers, pair agreement, and API usage.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from mirrorframe.io import sha256
from paper_p5_consensus import SOURCE, explicit_choice
from paper_p5_sources import load, store


def report(run, dest):
    protocol = load(run/'protocol.json')
    assert sha256(SOURCE/'frozen_drafts.json') == protocol['drafts']
    assert sha256(Path(__file__).with_name('paper_p5_consensus.py')) == protocol['worker']
    labels = {row['id']: row for row in load(run/'labels.json')}
    queue = {row['id'] for row in load(run/'review_queue.json')}
    tally = Counter()
    breakdown = {}
    review_reasons = Counter()
    final_status = {}
    usage = Counter()
    hashes = {}
    versions = Counter()
    for path in sorted(run.glob('*/*/*.json')):
        if path.relative_to(run).parts[0] not in ('production','pilot'):
            continue
        hashes[str(path.relative_to(run))]=sha256(path)
        for attempt in load(path)['attempts']:
            usage['attempts'] += 1
            if attempt.get('status')==200:
                versions[attempt['model']]+=1
                usage['successful']+=1
                usage['tokens']+=(attempt.get('usage') or {}).get('total_tokens',0)
    for r in load(SOURCE/'frozen_drafts.json'):
        image_hash = sha256(SOURCE/r['image'])
        assert image_hash == r['sha256']
        for frame in ('body','screen'):
            uid=hashlib.sha256((r['key']+'|'+frame).encode()).hexdigest()[:24]
            options=r['draft']['options'] if frame=='body' else ['Left','Right']
            votes=[]
            for model in protocol['models']:
                receipt=load(run/'production'/model/(uid+'.json'))
                assert receipt['image_sha256']==image_hash and receipt['id']==uid and receipt['model']==model
                raw=next((a['text'] for a in receipt['attempts'] if a.get('status')==200),'')
                vote=explicit_choice(raw,options)
                assert vote==receipt['choice']
                votes.append(vote)
                final_status.setdefault(model,Counter())[str(receipt['attempts'][-1]['status'])]+=1
            agreed=votes[0]==votes[1] and votes[0] in list('ABCD')
            status='consensus' if agreed else 'review'
            answer=options[ord(votes[0])-65] if agreed else None
            assert labels[uid]==dict(id=uid,status=status,answer=answer)
            assert (uid in queue)==(not agreed)
            if not agreed:
                reason = 'missing_or_invalid' if None in votes else 'abstention' if '?' in votes else 'different_options'
                review_reasons[reason]+=1
            tally[status]+=1
            breakdown.setdefault(r['family']+'/'+frame,Counter())[status]+=1
    assert len(labels)==800==sum(tally.values())
    dest.mkdir(exist_ok=False)
    for name in ('labels','inputs','review_queue'):
        store(dest/(name+'.json'),load(run/(name+'.json')))
    store(dest/'metrics.json',dict(run=str(run.resolve()),models=protocol['models'],pilot=load(run/'pilot_result.json'),
        counts=tally,breakdown=breakdown,review_reasons=review_reasons,production_status=final_status,usage=usage,returned_models=versions,label_origin='machine_consensus',
        interpretation='Gemini participates in annotation; its score against these labels measures agreement. Human reference remains separate.',
        protocol_sha256=sha256(run/'protocol.json'),receipts_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()))
    print(dict(tally),dict(usage),flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
