"""Blind format sensitivity for the pure-local quadruped observations.

Usage: paper_p1_point_format.py RUN SEED. Accept exactly the labeled point_2d
list representation in addition to the frozen decoder. Never relax target-box
validity, infer missing points, regenerate images or change an original request.
"""
from pathlib import Path
import sys

from native_joint_evidence import anatomical_option,PAWS
from paper_p1_direct import digest,save
from paper_p1_evidence import read
from paper_p1_local_tools import packet,valid


def matched(record):
    if not record['available'] or len(record['calls'])!=2:return None
    box=packet(record['calls'][0]['output'])['target']
    assert valid(box,4)
    value=packet(record['calls'][1]['output'])
    if not isinstance(value,list) or not value:return None
    centers={}
    for obj in value:
        if not isinstance(obj,dict) or set(obj)!={'label','point_2d'}:return None
        key=obj['label'];point=obj['point_2d']
        if not isinstance(key,str) or key not in PAWS or key in centers or not valid(point,2):return None
        centers[key]=point
    hit=[k for k,(x,y) in centers.items() if box[0]<=x<=box[2] and box[1]<=y<=box[3]]
    return hit[0] if len(hit)==1 else None


def main(run,seed):
    root=run/'pure_local';strict=root/str(seed);obs_seal=read(root/'seal.json');pred_seal=read(strict/'seal.json')
    rows=[]
    for item in read(run/'dev.json'):
        key=item['id'];obs=root/'records'/(key+'.json');p=strict/'rows'/obs.name
        assert digest(obs)==obs_seal[obs.name] and digest(p)==pred_seal[p.name]
        trace=read(obs);base=read(p);values=base['predictions']
        name=matched(trace) if base['requested'] and len(item['options'])==4 and not trace['match'] else None
        if name:
            axis=[anatomical_option(v) for v in item['options']]
            assert set(axis)==PAWS
            # Geometric selection is independent of presentation. Project onto each
            # actual displayed axis before recovering the original semantic index.
            outputs=[]
            for shift in range(len(axis)):
                order=[(shift+i)%len(axis) for i in range(len(axis))]
                displayed=[axis[i] for i in order];outputs.append(order[displayed.index(name)])
            values=outputs
        rows.append(dict(id=key,extra_unique_match=name,predictions=values))
    out=run/'local_point_format'/str(seed)
    save(out/'dev.json',rows)
    save(out/'seal.json',dict(dev=digest(out/'dev.json'),worker=digest(Path(__file__)),strict=digest(strict/'seal.json')))


if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
