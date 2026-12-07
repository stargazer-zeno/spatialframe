"""Measure matched dev reader latency for hybrid and pure-local P1c.

Usage: paper_p1_latency.py RUN SEED. Use one warmed frozen model and actual
cyclic forwards, sharing original-image work. Alternate order of the two marked
readouts. Combine stage times with the separately sourced tool observations.
"""
from pathlib import Path
import sys
import time
from native_chain_scores import load_new_model,rotations
from native_answer_rl import forward
from paper_p1_direct import MODELS,INPUT,digest,save
from paper_p1_crop import UPSTREAM
from paper_p1_evidence import read


def profile(run,seed):
    model,proc,_=load_new_model(MODELS/'Qwen3.5-4B',UPSTREAM/str(seed)/'adapter')
    import torch
    records=run/'pure_local'/str(seed)
    sealed=read(records/'seal.json')
    items=read(INPUT/'dev.json')
    folder=run/'reader_latency'/str(seed)
    def measure(image,crop,row):
        torch.cuda.synchronize()
        t=time.perf_counter()
        for _,_,opts in rotations(row['options']):
            forward(model,proc,dict(image=image,crop=crop,question=row['question'],options=opts))
        torch.cuda.synchronize()
        return time.perf_counter()-t
    with torch.inference_mode():
        measure(items[0]['image'],None,items[0])
        for index,row in enumerate(items):
            key=row['id'];dest=folder/'rows'/(key+'.json')
            if dest.exists():continue
            src=records/'rows'/dest.name
            assert digest(src)==sealed[dest.name]
            chain=read(src);local=read(run/'pure_local'/'records'/dest.name)
            raw=measure(row['image'],None,row)
            views={'hybrid':(row['observation'],row['crop']),
                   'local':(local.get('image'),local.get('crop'))}
            seconds={}
            for k in (('hybrid','local') if index%2==0 else ('local','hybrid')):
                im,crop=views[k]
                seconds[k]=measure(im,crop,row) if chain['requested'] and im else 0.
            save(dest,dict(id=key,raw=raw,marked=seconds))
    save(folder/'seal.json',{p.name:digest(p) for p in sorted((folder/'rows').glob('*.json'))})


def summarize(run,out):
    import numpy as np
    component=read(run/'cost/dev_tool_latency.json'); result={}
    for seed in component:
        rows=[]
        folder=run/'reader_latency'/seed
        sealed=read(folder/'seal.json')
        for tool in component[seed]['rows']:
            path=folder/'rows'/(tool['id']+'.json')
            assert digest(path)==sealed[path.name]
            reader=read(path)
            if tool['hybrid'] is None:continue
            totals={arm:reader['raw']+reader['marked'][arm]+tool[arm] for arm in ['hybrid','local']}
            rows.append(dict(id=tool['id'],**totals))
        result[seed]=dict(n=len(rows),rows=rows,**{arm:{k:float(fn([r[arm] for r in rows])) for k,fn in
            [('mean_s',np.mean),('p50_s',np.median),('p95_s',lambda x:np.percentile(x,95))]} for arm in ['hybrid','local']},
            mean_delta_s=float(np.mean([r['local']-r['hybrid'] for r in rows])))
    save(out/'dev_pipeline_latency.json',result)


if __name__=='__main__':
    run=Path(sys.argv[1])
    if sys.argv[2]=='report': summarize(run,Path(sys.argv[3]))
    else: profile(run,int(sys.argv[2]))
