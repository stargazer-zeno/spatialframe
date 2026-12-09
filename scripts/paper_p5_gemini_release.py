"""Independently check the single-model batch and export the accepted pairs and audit.

From the checkout run with the completed run directory and a new report directory.
Compares every released semantic label to the actual Gemini receipt and frozen original.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from mirrorframe.io import sha256
from paper_p5_sources import load, store
from paper_p5_gemini_only import MODEL, SOURCE, PREVIOUS


def export(run,dest):
    metrics=load(run/'metrics.json')
    pairs={r['pair_id']:r for r in load(run/'pairs.json')}
    dispositions={r['pair_id']:r for r in load(run/'dispositions.json')}
    bindings=load(run/'source_receipts.json')
    digest=hashlib.sha256()
    charges=Counter()
    families=Counter()
    for r in load(SOURCE/'frozen_drafts.json'):
        accepted=True
        for frame in ('body','screen'):
            uid=hashlib.sha256((r['key']+'|'+frame).encode()).hexdigest()[:24]
            cached=PREVIOUS/'production'/MODEL/(uid+'.json')
            assert sha256(cached)==bindings[uid]
            path=run/'retry'/MODEL/(uid+'.json')
            if path.exists():
                assert load(cached)['choice'] is None
                for a in load(path)['attempts']:
                    charges['attempts']+=1
                    if a['status']==200:
                        charges['successful']+=1
                        charges['tokens']+=(a.get('usage') or {}).get('total_tokens',0)
            else:
                path=cached
            receipt=load(path);digest.update(sha256(path).encode())
            options=r['draft']['options'] if frame=='body' else ['Left','Right']
            v=receipt['choice']
            assert receipt['model']==MODEL and receipt['image_sha256']==r['sha256'] and receipt['id']==uid
            assert dispositions[r['key']][frame]==v
            valid=v in list('ABCD'[:len(options)])
            accepted=accepted and valid
            if r['key'] in pairs:
                assert valid and any(a['status']==200 and MODEL in a['model'].lower() for a in receipt['attempts'])
                item=pairs[r['key']][frame]
                assert item['question']==r['draft'][frame+'_question'] and item['id']==uid
                assert item['answer']==options['ABCD'.index(v)] and sha256(item['image'])==r['sha256']
        assert accepted==(r['key'] in pairs)==dispositions[r['key']]['accepted']
        if accepted:families[r['family']]+=1
    assert len(pairs)==metrics['accepted_pairs']>=metrics['target'] and metrics['families']==families
    dest.mkdir(exist_ok=False)
    for n in ('pairs','dispositions','metrics','protocol'):
        (dest/(n+'.json')).write_bytes((run/(n+'.json')).read_bytes())
    store(dest/'audit.json',dict(independent_pair_count=len(pairs),new_usage=charges,receipt_set_sha256=digest.hexdigest(),
          hashes={p.name:sha256(p) for p in dest.glob('*.json')},source_binding_sha256=sha256(run/'source_receipts.json')))


if __name__=='__main__':
    export(Path(sys.argv[1]),Path(sys.argv[2]))
