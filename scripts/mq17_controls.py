"""Additional MQ17 checks from sealed outputs, after running mq17_score.

Usage: python -B scripts/mq17_controls.py RUN MQ8 MQ16 MQ10 RESULTS NEW.json.
The signed proxy contrast cancels the label. Check it without using a target
and separately report absolute sensitivity and actual grey-mask coverage.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from mq8_data import checked, digest, dump
from mq8_vlm import tag
from mq16_fit import load, verify, REVISIONS
from mq17_data import check
from mq17_stats import Sample, collect
from mq17_score import archive, join_mirror, replay, unpack


def coverage(rows):
    result={}
    for group in ('mirror','fixed','pilot'):
        areas=[]
        shifts=Counter()
        for row in rows:
            if row['group']!=group:
                continue
            masks=row['masks']
            if group!='mirror':
                # The white outline is opaque too. Black elsewhere identifies surviving pixels.
                rings=tag(Image.new('RGB',(1280,720)),row['points'],0).convert('L')
            for k,(x,y,d) in masks.items():
                if '_ref' in k:
                    continue
                p,q,w=masks[k[:-1]+'_ref'+k[-1]]
                dx,dy=abs(x-p),abs(y-q)
                check(d==w and max(dx,dy) in (d,2*d,3*d),'area or distance')
                shifts[(str(max(dx,dy)//d)+('_diagonal' if dx*dy else '_axis'))]+=1
                def fraction(a,b):
                    if group=='mirror':
                        return 1.
                    return rings.crop((a,b,a+d,b+d)).histogram()[0]/(d*d)
                areas.append((fraction(x,y),fraction(p,q)))
        a=np.array(areas)
        result[group]=dict(locations=len(areas),shifts=dict(shifts),mean_area=a.mean(0).tolist(),
                           min_area=a.min(0).tolist(),max_area=a.max(0).tolist())
    return result


def shift(values, args, ids, part):
    y,groups,proxy,assisted = [v[ids] for v in args[:4]]
    base,masked,ref=collect(values,ids,part)
    sample=Sample(groups)
    real_drop=(base[:,None,:]-masked)
    ref_drop=(base[:,None,:]-ref)
    raw=(real_drop-ref_drop).mean(2)
    i=np.arange(len(ids))
    tool=proxy^(y>0)
    delta1=(raw[i,proxy]-raw[i,1-proxy])*y
    delta2=raw[i,1-tool]-raw[i,tool]
    check(np.array_equal(delta1,delta2),'label cancellation')
    absolute=(np.abs(real_drop)-np.abs(ref_drop)).mean(2)
    def contrast(target, subset):
        ii=i[subset]
        if not len(ii):
            return None
        j=target[subset]
        d=absolute[ii,j]-absolute[ii,1-j]
        return dict(n=len(ii),**Sample(groups[subset]).summary(d))
    return dict(n=len(ids), masked_loss=sample.summary(real_drop.mean((1,2))*y),
                control_loss=sample.summary(ref_drop.mean((1,2))*y),
                tool_only=sample.summary(delta2),
                abs_proxy=contrast(proxy,proxy>=0), abs_left=contrast(proxy,y<0),
                abs_right=contrast(proxy,y>0),abs_assisted=contrast(assisted,assisted>=0))


def controls(run,m,a,o,primary):
    published=load(primary)
    rows=checked(run/'plan','items.jsonl','seal.json')
    check(published['plan']==load(run/'plan'/'seal.json'),'plan mismatch')
    archives={model:archive(run,model,rows) for model in REVISIONS}
    originals,index,y,folds,sources,_=verify(a)
    full,_,args=join_mirror(m,o,rows[:184],originals,index,y)
    out={}
    for model,(keys,z,h,meta) in archives.items():
        prev=published['models'][model]
        check(meta==prev['archive'],'source mismatch')
        heads,_=replay(model,a,originals,y,folds,sources[model][0])
        probes,letters,_=unpack(keys,z,h,len(rows),heads,folds[full])
        out[model]={}
        for field,values in [('readout',probes),('letters',letters)]:
            out[model][field]={}
            for key,ids in [('hand',np.arange(len(full))),('arm',np.flatnonzero(args[4])),
                            ('separate',np.flatnonzero(args[5]))]:
                part='hand' if key=='hand' else 'arm'
                r=shift(values,args,ids,part)
                target=prev[field][key][part]
                check(abs(target['signed']['mean']-(r['masked_loss']['mean']-
                      r['control_loss']['mean']))<1e-9,'signed mean mismatch')
                check(abs(target['proxy']['mean']-r['tool_only']['mean'])<1e-9,
                      'incorrect proxy')
                out[model][field][key]=r
    return dict(coverage=coverage(rows), models=out, code=digest(Path(__file__)),
                source=digest(primary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('run','mq8','mq16','mq10','results','out'):
        p.add_argument(field,type=Path)
    args=p.parse_args()
    dump(args.out,controls(args.run,args.mq8,args.mq16,args.mq10,args.results))
    print(args.out,'verified')
