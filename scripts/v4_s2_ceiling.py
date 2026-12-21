"""Post-hoc ceiling and all-correct source counts for the S2 analytical solver.

Usage: RUN S2_REPORT_DIR. Read frozen outcomes and exposed labels only after
the primary report. These target-informed upper bounds are not predictions.
"""
from pathlib import Path
import sys

import numpy as np

from v3_s4_evaluate import ASSETS,PINS
from v4_av2_frames import lines
from v4_s1_packet import read,save
from v4_s1_verify import require,filehash
from v4_s2_report import paired


def whole(mask,groups):
    _,indices=np.unique(groups,return_inverse=True)
    return np.bincount(indices,weights=~np.asarray(mask,dtype=bool))==0


def ceiling(hits):
    base=hits['none']
    single=base|hits['joint']|hits['mirror']
    best=single|hits['all']
    return dict(available_once=single,available_twice=best,
                second_only=best&~single,vulnerable=base&~(hits['joint']&hits['mirror']&hits['all']))


def assess(run,report):
    audit=read(report/'audit.json')
    for key in ('queries.json','decisions.json'):
        require(filehash(run/key)==audit['artifacts'][key],key)
    require(filehash(report/'3dsr.json')==audit['files']['3dsr.json'],'changed primary')
    q=read(run/'queries.json')
    out=read(run/'decisions.json')
    pin=Path('reports/v3_s0_readiness/seal.json')
    name='sealed_gold/3DSRBench.jsonl'
    require(filehash(pin)==PINS['v3_s0_readiness/seal.json'] and
            filehash(ASSETS/name)==read(pin)['manifests'][name],'label mismatch')
    gold={r['id']:r['answer_index'] for r in lines(ASSETS/name)}
    require([r['id'] for r in q]==[r['id'] for r in out],'alignment')
    groups=np.array([r['group'] for r in q])
    hits={'first':np.array([r['base']['first']==gold[r['id']] for r in out])}
    for k in ('none','joint','mirror','all','info','margin','best_one'):
        hits[k]=np.array([r['rules'][k]['y']==gold[r['id']] for r in out])
    primary=read(report/'3dsr.json')
    for k,x in hits.items():
        require(int(x.sum())==primary['metrics'][k]['correct'],'count drift')
    upper=ceiling(hits)
    aggregates={k:whole(h,groups) for k,h in {**hits,**upper}.items()
                if k not in ('second_only','vulnerable')}
    one=upper['available_once']
    result=dict(post_hoc=True,evidence_verified=False,n=len(out),source_groups=len(set(groups)),
                all_correct={k:int(h.sum()) for k,h in aggregates.items()},
                unbudgeted_oracle={k:int(v.sum()) for k,v in upper.items()},
                first_recoverable=int(sum(one&~hits['none'])),
                whole_none_vs_first=paired(aggregates['none'],aggregates['first'],np.unique(groups)),
                action_capture={k:int(sum(hits[k]&~hits['none']&one)) for k in ('info','margin')},
                inputs=dict(primary_sha256=filehash(report/'audit.json'),script=filehash(Path(__file__))))
    save(report/'ceiling.json',result)
    print(result)


if __name__=='__main__':
    assess(*map(Path,sys.argv[1:]))
