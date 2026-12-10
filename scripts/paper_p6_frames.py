"""Grade body, screen and joint decisions from sealed P5 same-target pairs.

Usage: P6_RUN P5_REPORT. Compare the frozen SFT, marked and geometry models on
both scales, separating the two asymmetric errors within each pair.
"""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from mirrorframe.io import sha256
from paper_p5_final_score import bootstrap
from paper_p5_sources import load, store


def analyze(run, report):
    protocol = load(run/'protocol.json')
    p = report/'questions.jsonl.gz'
    if sha256(p)!=load(report/'metrics.json')['questions'] or sha256(p)!=load(report/'independent_recount.json')['source']:
        raise ValueError('requires independently recounted P5 export')
    rows = defaultdict(dict)
    with gzip.open(p,'rt') as stream:
        for line in stream:
            r = json.loads(line)
            rows[r['size'],r['frame']][r['pair']] = r
    output = {}
    for size in ('4B','9B'):
        body,screen = rows[size,'body'],rows[size,'screen']
        keys = sorted(body)
        if len(keys)!=312 or set(keys)!=set(screen) or any(body[k]['group']!=screen[k]['group'] for k in keys):
            raise ValueError('incomplete pairing')
        interval = bootstrap([body[k]['group'] for k in keys])
        output[size] = {}
        for metric in protocol['p6a']['metrics']:
            result = output[size][metric] = {}
            both = {}
            for arm in protocol['p6a']['arms']:
                arrays = []
                for frame in (body,screen):
                    data = []
                    for seed in map(str,protocol['seeds']):
                        predictions = [frame[k]['seeds'][seed]['predictions'][arm] for k in keys]
                        correct = [(z[0]==frame[k]['gold'] if metric=='Vanilla' else all(x==frame[k]['gold'] for x in z))
                                   for k,z in zip(keys,predictions,strict=True)]
                        data.append(correct)
                    arrays.append(np.array(data))
                b,s = arrays
                both[arm] = (b&s).astype(int)
                levels = dict(body=b,screen=s,both=b&s,body_only=b&~s,screen_only=~b&s,neither=~b&~s)
                result[arm] = {n:dict(counts=v.sum(axis=1).tolist(),accuracy=float(v.mean()),ci95_pct=interval(v))
                               for n,v in levels.items()}
            result['paired_differences'] = {}
            for name,base in [('Init','R-Marked'),('R-Marked','SFT-Cyclic'),('Init','SFT-Cyclic')]:
                diff = both[name]-both[base]
                result['paired_differences'][name+' minus '+base] = dict(delta_pp=100*float(diff.mean()),
                     ci95_pp=interval(diff),fixed=(diff>0).sum(axis=1).tolist(),harmed=(diff<0).sum(axis=1).tolist())
    store(run/'frames.json',dict(pairs=312,groups=233,p5_questions=sha256(p),results=output))


if __name__=='__main__':
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
