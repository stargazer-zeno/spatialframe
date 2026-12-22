"""Audit actual final images and GPU readout. Usage: see --help.

For a real SymPL run, verify the observer archive against model input hashes
and separate canvas decoding from upstream failures. For the S3a controls,
verify all 4,040 original records against the exact saved input bytes. Demo
accepts one previously sealed author example and emits no benchmark numbers.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from mirrorframe.canvas_pixels_v4 import read
from v4_s3_assets import sha
from v4_s3_population import ASSETS,checked,write
from v4_s3_replay import inputs,parse
from v4_s3_visual_score import interpret as visual_choice
from v4_s3b_score import decisions,interpret,read_traces
from v4_s3b_verify import audit_demo
from v4_s3c_score import table
from v4_s3e_record import image_record
from v4_s3e_readout import PINS


def decode(im,trace):
    try:
        result=read(im)
    except ValueError:
        return None,'palette'
    i=result['answer']
    if i is None:
        return None,'ambiguous'
    category=trace['category']
    if category not in ('left_right','visibility','facing') or (category=='facing')!=result['two']:
        return None,'wrong_arity_or_task'
    if category=='facing':
        target=('red','blue')[i]
        matches=[k for k,v in trace['colors'].items() if v==target and k!='ref']
        if len(matches)!=1:
            return None,'mapping'
        return matches[0],'ok'
    return (('Left','Right') if category=='left_right' else ('Yes, Visible','Not'))[i],'ok'


def example(root,folder,out):
    result=audit_demo(root,folder)
    t=result['trace']
    with Image.open(folder/'layout.png') as im:
        entry,data=image_record(im,t)
        with Image.open(io.BytesIO(data)) as saved:
            name,status=decode(saved,t)
    if not entry['consumed'] or status!='ok':
        raise ValueError('no matched image')
    print(write(out,dict(cpu_demo=True,benchmark_questions=0,source=sha(folder/'seal.json'),
                     rgb=entry['rgb'],pixel_agrees_model=name==t['answer'],
                     pixel_agrees_geometry=name==result['analytic'],evidence_verified=False,
                     code={k:sha(Path('scripts')/k) for k in ('v4_s3e_record.py','v4_s3e_gpu_score.py')})))


def observed(folder,rows,prompts):
    base=folder/'canvases'
    seal=json.loads((base/'receipt.json').read_bytes())
    if (seal['script']!=sha(Path('scripts/v4_s3e_record.py')) or seal['source']!=sha(folder/'seal.json')
            or seal['images']!=sha(base/'images.zip') or seal['evidence_verified'] is not False):
        raise ValueError('unrecognized canvas archive')
    entries=json.loads(checked(base/'index.json',seal['entries']))
    if set(entries)!=set(rows):
        raise ValueError('missing trace')
    pred,reasons={},Counter()
    with ZipFile(base/'images.zip') as z:
        if sorted(z.namelist())!=sorted(k+'.png' for k,v in entries.items() if v is not None):
            raise ValueError('unexpected image membership')
        for uid,row in rows.items():
            response=decisions(row,prompts[uid])
            record=entries[uid]
            pixel=None
            status='not_rendered'
            if record is not None:
                with Image.open(io.BytesIO(z.read(uid+'.png'))) as im:
                    if image_record(im,row)[0]!=record:
                        raise ValueError('last-call drift')
                    if record['consumed']:
                        name,status=decode(im,row)
                        category,names=parse(prompts[uid])
                        pixel=interpret(category,names[1:],name)
                        if status=='ok' and pixel is None:
                            status='unmapped'
                    else:
                        status='not_consumed'
            elif row.get('colors'):
                raise ValueError('missing canvas')
            reasons[status]+=1
            pred[uid]=dict(response,pixel=pixel)
    return pred,reasons,seal


def digest_stream(scope,index,jobs):
    with ZipFile(scope/'visual_v2/overlays.zip') as overlay,ZipFile(scope/'reproject/layouts.zip') as canvas:
        for i,v in jobs.items():
            for mode in v:
                if mode=='raw':
                    asset,=index[i]['assets']
                    data=checked(ASSETS/asset['image'],asset['image_sha256'])
                elif mode=='color':
                    data=canvas.read(i+'.png')
                elif mode in ('boxes','grid'):
                    data=overlay.read(i+'-'+mode+'.png')
                else:
                    raise ValueError('unknown visual intervention')
                yield i,mode,sha256(data).hexdigest()


def check_record(row,expected):
    if ((row['uid'],row['condition'],row['input_sha256'])!=expected or
            not math.isfinite(row['seconds']) or row['seconds']<=0 or not isinstance(row['reply'],str)):
        raise ValueError('visual record mismatch')


def visual(scope,index,folder,prompts):
    seal=json.loads((folder/'seal.json').read_bytes())
    parent=json.loads(checked(scope/'visual_v2/seal.json',PINS['visual_v2']))
    if not seal['gpuq'] or seal['inputs']!=parent or seal['counts']!=parent['counts']:
        raise ValueError('not the planned single GPU visual controls')
    jobs=json.loads(checked(scope/'visual_v2/jobs.json',parent['prompts']))
    if set(jobs)!={i for i in prompts if not index[i]['train_overlap']}:
        raise ValueError('visual scope')
    if (sha(scope/'visual_v2/overlays.zip')!=parent['images'] or
            sha(scope/'reproject/layouts.zip')!=parent['source_layout']['images']):
        raise ValueError('unrecognized overlays')
    source=json.loads(checked(scope/'reproject/traces.json',parent['source_layout']['traces']))
    pred={i:dict.fromkeys(('raw','grid','boxes','color')) for i in jobs}
    raw=checked(folder/'replies.jsonl',seal['replies']).splitlines()
    counts=Counter()
    for r,expected in zip(map(json.loads,raw),digest_stream(scope,index,jobs),strict=True):
        check_record(r,expected)
        i,k,_=expected
        pred[i][k]=visual_choice(prompts[i],k,r['reply'])
        counts[k]+=1
    if counts!=parent['counts']:
        raise ValueError('coverage')
    for i in jobs:
        pred[i]['partition']=source[i].get('partition')
    return pred,counts,seal


def benchmark(kind,scope,folder,out):
    index,prompts=(inputs(scope,k) for k in ('index.json','sympl_prompts.json'))
    if kind=='sympl':
        rows,base=read_traces(folder,index,prompts)
        pred,counts,seal=observed(folder,rows,prompts)
        methods=('sympl','pixel','analytic')
        extra=dict(base=base,statuses=Counter(r['status'] for r in pred.values()))
    else:
        pred,counts,seal=visual(scope,index,folder,prompts)
        methods=('color','partition','raw','grid','boxes')
        extra={}
    gold=inputs(scope,'gold.json')
    clean=sorted(i for i in pred if not index[i]['train_overlap'])
    if len(clean)!=1029:
        raise ValueError('wrong clean population')
    groups=dict(clean=clean,clean_common=[i for i in clean if all(pred[i][m] is not None for m in methods)])
    if kind=='sympl':
        groups['full']=sorted(pred)
    results={}
    dense={i:{m:-1 if r[m] is None else r[m] for m in methods} for i,r in pred.items()}
    for name,ids in groups.items():
        if not ids:
            results[name]=dict(n=0)
            continue
        record=table(ids,index,dense,gold,methods)
        comparable=[i for i in ids if all(dense[i][k]>=0 for k in methods[:2])]
        record.update(n=len(ids),readout_comparable=len(comparable),
              readout_equal=sum(dense[i][methods[0]]==dense[i][methods[1]] for i in comparable))
        results[name]=record
    print(write(out,dict(kind=kind,source=seal,results=results,counts=counts,extra=extra,
                         scorer=sha(Path(__file__)),evidence_verified=False)))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('demo','sympl','visual'))
    parser.add_argument('scope',type=Path,help='S3a scope, or weights root for demo')
    parser.add_argument('folder',type=Path,help='complete model run')
    parser.add_argument('out',type=Path,help='new output JSON')
    args=parser.parse_args()
    if args.kind=='demo':
        example(args.scope,args.folder,args.out)
    else:
        benchmark(**vars(args))
