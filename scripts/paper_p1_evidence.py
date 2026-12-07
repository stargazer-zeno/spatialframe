"""Rebind historical physical forwards and anatomy to paper inputs, before grading.

Usage: paper_p1_evidence.py RUN. Validate every split, adapter, option axis and
original-order Agent replay. Save compact read-only inputs for cyclic ablations.
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import run_native_joint_evidence as joint
import native_request_official as official
from native_chain_scores import rotations, SEEDS
from paper_p1_direct import HIST,INPUT,digest,save

TEST=HIST/official.TEST.name
ROOT=HIST.parent.parent


def read(p):
    return json.loads(p.read_bytes())


def bank(run,split,seed):
    items=read(INPUT/(split+'.json'))
    parent=read(joint.OLD/str(seed)/'policy.json')
    policy=joint.old.gate.Policy.from_dict(parent)
    if split=='dev':
        assert joint.public_rows(joint.OLD,split)==items
        scores=joint.score_rows(joint.OLD,split,items,seed)
        p=Path('reports/native_joint_evidence_v1')/str(seed)/'dev_predictions.json.gz'
        expected=json.loads(gzip.decompress(p.read_bytes()))
        public={r['id']:r for r in read(joint.DEV_PUBLIC/'public_evidence.json')}
    else:
        assert read(TEST/'items.json')==items
        pred_path=TEST/('pred_'+str(seed)+'.json')
        assert digest(pred_path)==read(TEST/'blind.json')[str(seed)]
        pred=read(pred_path)
        expected=pred['rows']
        public={r['id']:r for r in read(TEST/'evidence.json')}
        sources={k:digest(TEST/f) for k,f in [('raw','inputs.json'),('marked','items.json')]}
        scores=[]
        for item in items:
            def fetch(mode):
                v=read(TEST/str(seed)/mode/(item['id']+'.json'))
                assert (v['id'],v['weight'],v['source'])==(item['id'],pred['adapter_sha256'],sources[mode])
                a=np.asarray(v['scores']);n=len(item['options'])
                assert a.shape==(n,n) and np.isfinite(a).all()
                return v['scores']
            raw=fetch('raw')
            marked=fetch('marked') if item['observation'] else raw
            scores.append([dict(shift=s,original_slot=o,direct=raw[s],marked=marked[s])
                           for s,o,_ in rotations(item['options'])])
    out=[]
    for item,vs,ref in zip(items,scores,expected,strict=True):
        assert ref['id']==item['id']
        q=joint.old.question(item,vs)
        first=joint.old.decisions([item],[q],policy)[0]
        evidence=public.get(item['id']) if joint.joint.eligible(item) else None
        decision=joint.joint.enhance(item,first,vs,evidence)
        assert decision['agent']==ref['agent' if split=='dev' else 'parent']
        out.append(dict(id=item['id'],values=vs,side=decision['side'],match=decision['match'],
                        route=decision['request'],init=decision['agent'],geo_zero=decision['zero']))
    save(run/'ablation_inputs'/str(seed)/(split+'.json'),out)
    print(seed,split,len(out),flush=True)


if __name__=='__main__':
    run=Path(sys.argv[1])
    for split in ('dev','test'):
        for seed in SEEDS: bank(run,split,seed)
    save(run/'ablation_inputs'/'seal.json',{str(p.relative_to(run)):digest(p) for p in sorted((run/'ablation_inputs').glob('*/*.json'))})
