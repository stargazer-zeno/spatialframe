"""Audit complete SymPL controller, analytic decisions and final colors.

Usage: S3A_RUN S3D_RUN MODEL_ROOT S3E_RECORDED_GPU_RUN NEW_REPORT_DIR
[--visual SEALED_VISUAL_RUN]. Recheck upstream seals and all RGB inputs.
Only after all predictions are bound, use gold and flip IDs for full and
train-disjoint paired comparisons. Never send an answer back to inference.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import io
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image
from mirrorframe.canvas_pixels_v4 import read
from v4_s3_assets import sha
from v4_s3_population import checked,write
from v4_s3_replay import inputs,parse,SCOPE_SHA
from v4_s3_score import SEED,paired
from v4_s3_visual import upstream,color_prompt
from v4_s3b_score import read_traces,normalize
from v4_s3d_scene_score import pair_ids,read_decisions
from v4_s3d_attribution import attribute
from v4_s3e_gpu_score import observed,visual as read_visual

PLAN='6266f32b82cb3ce0f5f116ee0b3b128a54a86b34e3f028f900ef7d1094b2882f'
METHODS=('sympl','pixel','analytic','s3d')
VISUAL=('raw','grid','boxes','color','partition')


def final_color(row,im,prompt_hashes):
    """Use the actually displayed colors, independently of object names."""
    if im is None:
        return 'no_final_input'
    last=row['calls'][-1]
    try:
        view=read(im)
    except ValueError:
        return 'unsupported_image'
    key=(row.get('category'),view['two'])
    if key not in prompt_hashes or last['prompt_sha256']!=prompt_hashes[key]:
        return 'other_prompt'
    if view['answer'] is None:
        return 'ambiguous_pixels'
    words=('red','blue') if view['two'] else ('yellow','black')
    text=last['answer'].casefold()
    hits=[j for j,word in enumerate(words) if word in text]
    if not hits:
        return 'unparsed'
    if len(hits)>1:
        return 'multiple_colors'
    return 'match' if hits[0]==view['answer'] else 'mismatch'


def colors(root,folder,rows):
    parser=upstream(root,'prompts').PromptParser(None)
    hashes={}
    for task in ('visibility','left_right','facing'):
        text=color_prompt(parser,task)
        hashes[task,task=='facing']=sha256(json.dumps([text]).encode()).hexdigest()
    result={}
    base=folder/'canvases'
    receipt=json.loads((base/'receipt.json').read_bytes())
    entries=json.loads(checked(base/'index.json',receipt['entries']))
    with ZipFile(base/'images.zip') as z:
        for uid,row in rows.items():
            e=entries[uid]
            if not e or not e['consumed']:
                result[uid]='no_final_input'
                continue
            with Image.open(io.BytesIO(z.read(uid+'.png'))) as im:
                if sha256(im.tobytes()).hexdigest()!=e['rgb']:
                    raise ValueError('image identity')
                result[uid]=final_color(row,im,hashes)
    return result


def check_names(record,question):
    task,names=parse(question)
    converted=[normalize(n) for n in names]
    extracted=sorted(normalize(n) for n in record.get('names',[]))
    return dict(category=record.get('category')==task,
                viewer=normalize(record.get('viewer') or '')==converted[0],
                names=sorted(converted)==extracted)


def times(values):
    v=np.asarray(values,dtype=np.float64)
    if not len(v):
        return dict(n=0)
    if v.min()<0 or not np.isfinite(v).all():
        raise ValueError('invalid latency')
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),
                p95=float(np.quantile(v,.95)),total=float(v.sum()))


def difference(ids,index,answers,gold,left,right):
    y=np.array([gold[i] for i in ids])
    a,b=[np.array([answers[i][m] for i in ids]) for m in (left,right)]
    groups=np.array([index[i]['group'] for i in ids])
    common=(a>=0)&(b>=0)
    events=Counter(attribute(x,z,t) for x,z,t in zip(a,b,y,strict=True))
    delta=paired(groups,a,b,y)
    if (delta['wins']!=events['fix']+events['added_correct'] or
            delta['losses']!=events['break']+events['lost_correct']):
        raise ValueError('inconsistent coverage')
    return dict(delta=delta,events=events,common=int(common.sum()),
                common_delta=paired(groups[common],a[common],b[common],y[common]) if common.any() else None)


def pair_summary(ids,pairs,index,answers,gold,methods):
    members=set(ids)
    matched=[(i,j) for i,j in pairs if i in members and j in members]
    if 2*len(matched)!=len({i for pair in matched for i in pair}):
        raise ValueError('repeated pair')
    result=dict(n=len(matched),unpaired=len(ids)-2*len(matched))
    for tag in ('all','change','preserve'):
        subset=[(i,j) for i,j in matched if tag=='all' or (gold[i]!=gold[j])==(tag=='change')]
        if not subset:
            continue
        groups=[index[i]['group'] for i,j in subset]
        scores={}
        joint={}
        for m in methods:
            a,b=[np.array([answers[p[k]][m] for p in subset]) for k in (0,1)]
            y,z=[np.array([gold[p[k]] for p in subset]) for k in (0,1)]
            ok=(a>=0)&(b>=0)
            joint[m]=((a==y)&(b==z)).astype(int)
            scores[m]=dict(available=int(ok.sum()),both=int(joint[m].sum()),
                follows_change=int((ok&((a!=b)==(y!=z))).sum()))
        delta={m:paired(groups,joint['sympl'],joint[m],np.ones(len(subset),int))
               for m in methods if m!='sympl'}
        result[tag]=dict(n=len(subset),groups=len(set(groups)),scores=scores,sympl_minus=delta)
    return result


def summary(ids,index,rows,details,answers,gold,pairs,methods):
    timing=times([rows[i]['seconds'] for i in ids])
    calls=[c['seconds'] for i in ids for c in rows[i]['calls']]
    model=times(calls)
    final=times([rows[i]['calls'][-1]['seconds'] for i in ids if details[i]['color']!='no_final_input'])
    scores={m:dict(correct=sum(answers[i][m]==gold[i] for i in ids),
                   available=sum(answers[i][m]>=0 for i in ids)) for m in methods}
    delta={m:difference(ids,index,answers,gold,'sympl',m) for m in methods if m!='sympl'}
    if 'raw' in methods:
        for m in ('grid','boxes','color'):
            delta[m+'_minus_raw']=difference(ids,index,answers,gold,m,'raw')
    category=Counter(details[i]['status'] for i in ids)
    checks={k:sum(details[i][k] for i in ids) for k in ('category','viewer','names')}
    stages=Counter(details[i]['color'] for i in ids)
    return dict(n=len(ids),groups=len({index[i]['group'] for i in ids}),scores=scores,
                contrasts=delta,status=category,exact_text_checks=checks,final_color=stages,
                pipeline_seconds=timing,all_call_seconds=model,last_canvas_call_seconds=final,
                mirror=pair_summary(ids,pairs,index,answers,gold,methods))


def evaluate(scope,run,root,folder,out,visual=None):
    checked(Path('reports/v4_s3f_sympl/protocol.md'),PLAN)
    index,questions,prompts=(inputs(scope,k) for k in ('index.json','questions.json','sympl_prompts.json'))
    rows,receipt=read_traces(folder,index,prompts)
    answers,counts,png=observed(folder,rows,prompts)
    scene,_,sensors=read_decisions(scope,run,questions)
    flags=colors(root,folder,rows)
    predictions={}
    details={}
    for uid,r in sorted(rows.items()):
        q=prompts[uid]
        cat,names=parse(q)
        expected={'left_right':['on the left','on the right'],'visibility':['in front of','behind'],
                  'facing':list(names[1:])}
        if expected[cat]!=[s.lower() for s in questions[uid]['options']]:
            raise ValueError('question mapping')
        src=answers[uid]
        predictions[uid]={k:-1 if src[k] is None else src[k] for k in METHODS[:-1]}
        predictions[uid]['s3d']=scene[uid]['joint']
        details[uid]=dict(check_names(r,q),color=flags[uid],status=src['status'],
                         seconds=r['seconds'],calls=len(r['calls']))
    control=None
    if visual is not None:
        other,_,control=read_visual(scope,index,visual,prompts)
        for i,rec in other.items():
            predictions[i].update({k:-1 if rec[k] is None else rec[k] for k in VISUAL})
    gold=inputs(scope,'gold.json')
    pairs=pair_ids(index,scene,gold)
    if any(questions[i]['options']!=questions[j]['options'] for i,j in pairs if i in prompts and j in prompts):
        raise ValueError('incommensurate pair')
    groups=defaultdict(list)
    for i in sorted(predictions):
        for key in ('full','clean'):
            if key=='clean' and index[i]['train_overlap']:
                continue
            groups[key].append(i)
            groups[key+'/'+index[i]['sympl']].append(i)
            if key=='clean' and visual and predictions[i]['partition']>=0:
                groups['visual_common'].append(i)
    if len(groups['full'])!=1039 or len(groups['clean'])!=1029 or (visual and len(groups['visual_common'])!=991):
        raise ValueError('wrong denominator')
    result={}
    for name,ids in groups.items():
        methods=METHODS+(VISUAL if visual and not name.startswith('full') else ())
        result[name]=summary(ids,index,rows,details,predictions,gold,pairs,methods)
    out.mkdir(parents=True)
    files={'summary.json':write(out/'summary.json',result),
           'predictions.json':write(out/'predictions.json',dict(predictions=predictions,details=details))}
    print(write(out/'audit.json',dict(files=files,scope=SCOPE_SHA,protocol=PLAN,source=receipt,
             s3d=sensors['replay']['sha256'],canvas=png,canvas_status=counts,visual=control,
             script=sha(Path(__file__)),bootstrap=dict(draws=10000,seed=SEED),evidence_verified=False)))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for key in ('scope','run','root','folder','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--visual',type=Path)
    evaluate(**vars(parser.parse_args()))
