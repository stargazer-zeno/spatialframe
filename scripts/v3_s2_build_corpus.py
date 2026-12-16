"""Build S2 train and blind inputs from frozen S1 caches. Usage: RUN [--blind].

Writes question-indexed canvases, separate public and supervision manifests,
and source/fold provenance. Synthetic labels are machine geometry, unverified.
"""
import argparse
import copy
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from mirrorframe.depth_3d_local import project_box
from mirrorframe.spatial_grammar_v3 import SpatialQuerySpec, parse_spatial_query
from mirrorframe.up_sympl_layout import Layout, render_layout, xview_layout
from v3_s1_baselines import population
from v3_s1_extract_and_baseline import ROOT, checked, digest, save_new

REPORT = ROOT/'reports/v3_s1_up_sympl'
S1 = ROOT/'artifacts/runs/v3_s1_20261216T051701Z_pengxingchen-91'
R0 = ROOT/'reports/v2_r0_readiness'
NATIVE = ROOT/'data/annotations/native_final_review_v2'


def atom(path, data):
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_bytes(data)
    tmp.replace(path)


def disjoint(a, b):
    return a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1]


def side(text):
    return text.replace('left','TEMP').replace('right','left').replace('TEMP','right')


def layout(row,frames):
    spec = SpatialQuerySpec(**row['geometry_query']) if 'geometry_query' in row else None
    return render_layout(row,frames,spec=spec)


def fault(row, frames, kind):
    """Modify only the observed geometry. None indicates no applicable intervention."""
    fs = copy.deepcopy(frames)
    cache = fs[0]
    if kind=='remove':
        return Layout(Image.new('RGB',(512,512),'#14181F'),'Observation unavailable.',
                      tuple(row['options']),0.,('missing_entity',),None)
    local = cache['legacy'].get(row['id'])
    if local is not None:
        if not local['scores']:
            return None
        j = int(np.argmax(local['scores']))
        cand = local['candidates'][j]
        if kind=='wrong_box':
            others = [i for i,c in enumerate(local['candidates']) if disjoint(cand['box'],c['box'])
                      and local['owners'][c['owner_index']] is not None]
            if not others:
                return None
            local['scores'][others[0]] = max(local['scores'])+1
        elif kind=='side_flip':
            cand['anatomy'] = side(cand.get('anatomy') or '')
            idx = local['owners'][cand['owner_index']]
            if idx is None:
                return None
            a,_,b,_ = cache['objects'][idx]['box']
            x,y,u,v = cand['box']
            cand['box'] = [a+b-u,y,a+b-x,v]
            cand['joints'] = []
    if kind=='depth_swap':
        objs = cache['objects']
        if len(objs)<2:
            return None
        a,b = objs[-2:]
        a['p'][2],b['p'][2] = b['p'][2],a['p'][2]
    if kind in ('azimuth_flip','narrow_wedge'):
        for obj in cache['objects']:
            f = obj.get('fusion',{})
            if kind=='azimuth_flip' and f.get('mu_fuse') is not None:
                f['mu_fuse'] = math.remainder(f['mu_fuse']+math.pi,2*math.pi)
            if kind=='narrow_wedge':
                f['sigma_theta'] = math.pi
                obj['sigma_p'] = [max(abs(z),.5) for z in obj['p']]
    return layout(row,fs)


class Inputs:
    def __init__(self):
        seal = json.loads(checked(REPORT/'blind_seal.json','267af15aa481f84da648b042fe043ff81d7b418cd1df4bf2959aa18413a01b45'))
        checked(REPORT/'protocol.json',seal['protocol'])
        checked(REPORT/'protocol_eval_v3.json',seal['population'])
        self.seals = seal['files']
        self.geom = self.read('geometry_seal.json')
        self.extra = self.read('supplement_seal.json')
        self.alias = self.read('depth_aliases.json')['interchangeable_depth']
        self.pixels = self.read('pixel_index.json')
        rows = population(REPORT)
        self.train = [r for r in rows if (r['benchmark'],r['subset'])==('MirrorQA','train')]
        self.eval = [r for r in rows if (r['benchmark'],r['subset'])!=('MirrorQA','train')]
        train = {self.pixels[r['image_sha256']] for r in self.train}
        evaluation = {self.pixels[a['image_sha256']] for r in self.eval for a in [r,*r['extra_images']]}
        if len(train)!=2247 or len(self.eval)!=9905 or train & evaluation:
            raise ValueError('decoded RGB population or overlap')

    def read(self,name):
        return json.loads(checked(S1/name,self.seals[name]))

    def geometry(self,asset):
        key = asset['image_sha256']
        entry = self.geom[key]
        base = entry.get('key',key)
        cache = json.loads(checked(S1/'geometry'/base[:2]/(base+'.json'),entry['objects']))
        if key in self.extra:
            patch = json.loads(checked(S1/'supplement'/(key+'.json'),self.extra[key]))
            for idx,update in patch['posture'].items():
                cache['objects'][int(idx)].update(update)
            cache['objects'].extend(patch['objects'])
            cache['detections'].update(patch['detections'])
        return cache

    def depth(self,key):
        key = self.alias.get(key,key)
        entry = self.geom[key]
        base = entry.get('key',key)
        with np.load(io.BytesIO(checked(S1/'geometry'/base[:2]/(base+'.npz'),entry['depth']))) as f:
            return f['depth'],float(f['f_px'])


def sources(inputs):
    folds = json.loads(checked(R0/'train_5fold.json','afdf0fbcf2550377bc2dea7593c2ec93a3fef4d4dc050e1cdde0a4ef3169a00e'))
    labels = {r['id']:r for r in map(json.loads,checked(NATIVE/'train_gold.jsonl',
              '3a9f93420974e7c2b2ffdab28570dc63b31485d922ba01a3a02e1b16f6291285').splitlines())}
    public = {r['id']:r for r in inputs.train}
    groups = {}
    result = []
    for f in folds:
        r = public[digest(('MirrorQA|train|'+f['id']).encode())]
        y = labels[f['id']]
        if (r['image_sha256']!=f['image_sha256'] or r['source_group']!=digest(f['source_group'].encode())
            or groups.setdefault(f['source_group'],f['fold'])!=f['fold'] or len(r['options'])!=y['n']):
            raise ValueError('R0 identity mismatch')
        result.append((r,f,ord(y['answer'])-65))
    return result


def observed_part(part,category):
    """Name a measured joint envelope from its actual S1 pose indices."""
    side_name=(part.get('anatomy') or '').replace('_',' ')
    js=set(part.get('joints',[]))
    if not js or not side_name:
        return None
    if category=='animal':
        if 'eye' in side_name:
            return side_name
        if 'front' in side_name or 'hind' in side_name:
            return side_name+(' paw' if len(js)==1 else ' leg')
        return None
    if category!='human' or side_name not in ('left','right'):
        return None
    if js<=set(range(91,133)):
        noun='hand'
    elif js<={15,16,17,18,19,20,21,22}:
        noun='ankle' if len(js)==1 else 'foot'
    elif js<= {5,6,7,8,9,10}:
        noun='arm' if len(js)>1 else ('wrist' if js & {9,10} else 'elbow' if js & {7,8} else 'shoulder')
    elif js<= {11,12,13,14,15,16}:
        noun='leg' if len(js)>1 else 'knee' if js & {13,14} else 'hip'
    else:
        return None
    return side_name+' '+noun


def entities(inputs,r,c,verified=False):
    """Use unique confident anatomical detections from the largest observed subject."""
    local = c['legacy'][r['id']]
    if not c['objects']:
        return None,[]
    def area(o):
        x,y,u,v = o['box']
        return (u-x)*(v-y)
    idx = max(range(len(c['objects'])),key=lambda i:area(c['objects'][i]))
    owner = c['objects'][idx]
    selected = {}
    for part in sorted(local['candidates'],key=lambda p:-p['score']):
        if local['owners'][part['owner_index']]!=idx or part['score']<.55 or not part.get('anatomy'):
            continue
        term = part['anatomy'].replace('_',' ')
        if 'eye' not in term:
            term += ' paw' if owner['category']=='animal' else (' foot' if any(i>=15 for i in part.get('joints',[])) else ' hand')
        if verified:
            term=observed_part(part,owner['category'])
            if term is None:
                continue
        selected.setdefault(term,part)
    if not selected:
        return owner,[]
    depth,f = inputs.depth(r['image_sha256'])
    out = []
    for term,p in selected.items():
        loc = project_box(depth,f,p['box'])
        if loc and loc['n_inliers']>=4:
            out.append(dict(**loc,name=term,score=p['score'],box=p['box']))
    return owner,out


def proposals(inputs,r,c,verified=False):
    owner,points = entities(inputs,r,c,verified)
    if owner is None:
        return
    w,h = c['size']
    base = dict(id=r['id']+'-derived',benchmark='Synthetic',subset='Relation')
    subject = 'largest animal' if owner['category']=='animal' else 'largest person'
    def make(frame,rel,q,opts,objs,names,subset):
        row = dict(base,question=q,options=opts,subset=subset)
        cache = dict(objects=objs,detections={name:[j] for j,name in enumerate(names)},legacy={})
        ref = names[0] if frame=='F_ALLO' else 'camera'
        targets = names[1:] if frame=='F_ALLO' else names
        row['geometry_query'] = dict(frame=frame,relation=rel,ref_entity=ref,target_entities=tuple(targets))
        return frame,rel,row,[cache]
    ref = 'the '+subject
    others = [o for o in c['objects'] if o is not owner and disjoint(o['box'],owner['box'])]
    others.sort(key=lambda o: (o['box'][2]-o['box'][0])*(o['box'][3]-o['box'][1]))
    outside = []
    for i,o in enumerate(others):
        cat = 'animal' if o['category']=='animal' else 'person'
        if len(others)==1:
            name = 'other '+cat
        else:
            name = ('smallest' if i==0 else 'second smallest' if i==1 else 'third smallest' if i==2 else 'fourth smallest' if i==3 else 'fifth smallest')+' other '+cat
        outside.append(dict(o,name=name,external=True))
    points = points+outside
    for t in points:
        name = t['name'] if t.get('external') else t['name']+' of the '+subject
        a,b,u,v=t['box']
        for axis,pos,size,opts in [('REL_LR',(a+u)/2,w,['left','right']),('REL_UD',(b+v)/2,h,['above','below'])]:
            if abs(pos/size-.5)>=.08:
                q=f'Where is the {name} located with respect to the camera?'
                # Orthographic image-plane query uses the measured box center.
                obj=dict(t,p=[(a+u)/2-w/2,h/2-(b+v)/2,1],sigma_p=[.5,.5,0])
                yield make('F_CAM',axis,q,opts,[obj],[name],'Relation')
        if not t.get('external') or (owner['fusion']['kappa_fuse'] or 0)<1.2:
            continue
        for rel,pred,opts in [('REL_LR','on the left or right of',['left','right']),
                              ('REL_VIS','in front of or behind',['in front of','behind'])]:
            # The parser accepts a single predicate before "me".
            q=f"From {ref}'s perspective, is the {name} {pred.split(' or behind')[0]} me?"
            if rel=='REL_VIS':
                opts=['yes','no']
            yield make('F_ALLO',rel,q,opts,[owner,t],[subject,name],'intrinsic')
    for j,t in enumerate(points):
        for u in points[j+1:]:
            if not disjoint(t['box'],u['box']):
                continue
            names=[z['name'] if z.get('external') else z['name']+' of the '+subject for z in (t,u)]
            if abs(t['p'][2]-u['p'][2])>=3*math.hypot(t['sigma_p'][2],u['sigma_p'][2]) and t['p'][2]!=u['p'][2]:
                objs=[dict(z,p=[0,0,z['p'][2]]) for z in (t,u)]
                yield make('F_CAM','REL_CLOSER','Which is closer to the camera?',names,objs,names,'Distance')
            if (t.get('external') or u.get('external')) and (owner['fusion']['kappa_fuse'] or 0)>=1.2:
                for rel,q,sub in [('REL_CLOSER',f'Which is closer to {ref}?','intrinsic'),
                                  ('REL_FACING',f'Which object is {ref} facing towards?','multi_object_facing')]:
                    yield make('F_ALLO',rel,q,names,[owner,t,u],[subject,*names],sub)


def xview(r,c):
    if len(c['objects'])!=1:
        return None
    o=c['objects'][0]
    w,h=c['size']
    x,y,u,v=o['box']
    cut=int(.18*w)
    if cut<1 or x<cut or u>w-cut:
        return None
    starts=[0,cut] if int(r['id'][:2],16)%2 else [cut,0]
    row=dict(r,subset='Multi-view_Reasoning',question='Between the left and right crops, which way does the subject shift in apparent horizontal bearing?',options=['left','right'])
    frames=[]
    for start in starts:
        angle=math.atan2((x+u)/2-start-(w-cut)/2,c['f_px'])
        pt=dict(o,oa=dict(mu_oa=angle,sigma_theta_oa=.5/c['f_px']))
        frames.append(dict(objects=[pt],detections={'subject':[0]},legacy={}))
    ans=int(starts[1]<starts[0])
    return row,frames,ans,[[s,0,s+w-cut,h] for s in starts]


def emit(run,src,key,row,view,kind,frame,rel,crops=None):
    folder=run/'canvas'/key[:2]
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/(key+'.png')
    data=io.BytesIO()
    view.image.save(data,'PNG')
    atom(dest,data.getvalue())
    return dict(id=key,parent=src['id'],question=row['question'],options=row['options'],
                assets=[{k:a[k] for k in ('image','image_sha256')} for a in [src,*src['extra_images']]],
                frame=frame,relation=rel,crops=crops,canvas=str(dest.relative_to(run)),
                canvas_sha256=digest(data.getvalue()),proposal=view.geometric_index,
                margin=view.m_proj,flags=view.flags,hint=view.question,kind=kind)


def build(run,blind=False):
    inp=Inputs()
    if blind:
        def eval_one(r):
            frames=[inp.geometry(a) for a in [r,*r['extra_images']]]
            spec=parse_spatial_query(r)
            clean=render_layout(r,frames)
            rows=[]
            kinds=['clean']+(['remove','side_flip','azimuth_flip','wrong_box'] if (r['benchmark'],r['subset'])==('MirrorQA','dev') else [])
            for kind in kinds:
                view=clean if kind=='clean' else fault(r,frames,kind)
                item=emit(run,r,r['id']+'-'+kind,r,view or clean,kind,spec.frame,spec.relation)
                item['applicable']=kind=='clean' or (view is not None and view.image.tobytes()!=clean.image.tobytes())
                rows.append(item)
            return rows
        with ThreadPoolExecutor(6) as pool:
            data=[x for batch in pool.map(eval_one,inp.eval) for x in batch]
        save_new(run/'eval.json',data)
        return
    bank=sources(inp)
    rng=random.Random(20261125)
    rng.shuffle(bank)
    limits={'F_CAM':{'REL_LR':300,'REL_UD':300,'REL_CLOSER':300},
            'F_ALLO':{'REL_LR':225,'REL_VIS':225,'REL_CLOSER':225,'REL_FACING':225}}
    count=Counter()
    rows=[]
    labels={}
    for r,f,y in bank:
        c=inp.geometry(r)
        def record(frame,rel,row,fs,clean,answer,crops=None):
            key=r['id']+'-'+frame+'-'+rel
            kind='clean'
            view=clean
            if clean.geometric_index is not None and rng.random()<.30:
                kinds=['narrow_wedge']
                if frame in ('F_ALLO','F_BODY'):
                    kinds+=['azimuth_flip']
                if frame=='F_BODY':
                    kinds+=['wrong_box']
                if rel in ('REL_CLOSER','REL_VIS'):
                    kinds+=['depth_swap']
                rng.shuffle(kinds)
                for k in kinds:
                    trial=fault(row,fs,k)
                    if trial and trial.image.tobytes()!=clean.image.tobytes():
                        kind,view=k,trial
                        break
            item=emit(run,r,key,row,view,kind,frame,rel,crops)
            item.update(fold=f['fold'],source_group=f['source_group'],source_id=f['id'])
            rows.append(item)
            labels[key]=answer
            count[frame,rel]+=1
        record('F_BODY','REL_CHIRALITY',r,[c],render_layout(r,[c]),y)
        xv=xview(r,c)
        if xv and count['F_XVIEW','REL_XVIEW']<275:
            row,fs,answer,crops=xv
            record('F_XVIEW','REL_XVIEW',row,fs,xview_layout(row,fs,True),answer,crops)
        done=set()
        for frame,rel,row,fs in proposals(inp,r,c):
            if (frame,rel) in done or count[frame,rel]>=limits[frame][rel]:
                continue
            view=layout(row,fs)
            if view.geometric_index is None or view.m_proj<math.erf((2.5 if frame=='F_ALLO' else 2)/math.sqrt(2)):
                continue
            record(frame,rel,row,fs,view,view.geometric_index)
            done.add((frame,rel))
        if count['F_BODY','REL_CHIRALITY']%100==0:
            print(dict(count),flush=True)
    if len(labels)!=len(rows) or not 4000<=len(rows)<=4600 or any(count[f,r]==0 for f in limits for r in limits[f]):
        raise ValueError(('training coverage',count))
    save_new(run/'train.json',rows)
    save_new(run/'labels.json',labels)
    save_new(run/'corpus.json',dict(count=len(rows),conditions=dict(Counter(r['kind'] for r in rows)),
             relations={f+'/'+k:v for (f,k),v in count.items()},train_pixels=2247,evaluation_questions=9905,
             pixel_overlap=0,evidence_verified=False,train_sha256=digest((run/'train.json').read_bytes()),
             labels_sha256=digest((run/'labels.json').read_bytes())))


def balance(run):
    """Fill scarce allocentric strata with additional distinct observer/target tuples."""
    rows=json.loads((run/'train.json').read_bytes())
    labels=json.loads((run/'labels.json').read_bytes())
    rows=[r for r in rows if r['frame'] in ('F_BODY','F_XVIEW')]
    labels={r['id']:labels[r['id']] for r in rows}
    inp=Inputs()
    bank=sources(inp)
    rng=random.Random(20261126)
    rng.shuffle(bank)
    counts=Counter(r['relation'] for r in rows if r['frame']=='F_ALLO')
    relations=('REL_LR','REL_VIS','REL_CLOSER','REL_FACING')
    camera=Counter()
    for r,f,_ in bank:
        if all(counts[k]>=225 for k in relations) and len(camera)==3 and min(camera.values())>=300:
            break
        cache=inp.geometry(r)
        if len(camera)<3 or min(camera.values())<300:
            used=set()
            for frame,rel,row,fs in proposals(inp,r,cache,verified=True):
                if frame!='F_CAM' or camera[rel]>=300 or rel in used:
                    continue
                clean=layout(row,fs)
                if clean.geometric_index is None or clean.m_proj<math.erf(2/math.sqrt(2)):
                    continue
                kind='clean'
                view=clean
                if rng.random()<.30:
                    kind=rng.choice(['narrow_wedge','depth_swap'] if rel=='REL_CLOSER' else ['narrow_wedge'])
                    trial=fault(row,fs,kind)
                    if trial and trial.image.tobytes()!=clean.image.tobytes():
                        view=trial
                    else:
                        kind='clean'
                key=r['id']+'-cam-joint-'+rel
                item=emit(run,r,key,row,view,kind,frame,rel)
                item.update(fold=f['fold'],source_group=f['source_group'],source_id=f['id'])
                rows.append(item)
                labels[key]=clean.geometric_index
                camera[rel]+=1
                used.add(rel)
        objects=cache['objects']
        def area(o):
            a,b,u,v=o['box']
            return (u-a)*(v-b)
        objects=sorted(objects,key=area,reverse=True)
        # Rank within species and reject nearly equal apparent sizes. All nouns
        # refer to distinct subjects identifiable on the unmarked RGB scene.
        names={}
        for category,noun in [('human','person'),('animal','animal')]:
            group=[j for j,o in enumerate(objects) if o['category']==category]
            for rank,j in enumerate(group):
                if any(i!=j and abs(area(objects[i])/area(objects[j])-1)<.12 for i in group):
                    continue
                names[j]=(noun if len(group)==1 else
                          ['largest','second largest','third largest','fourth largest','fifth largest','sixth largest'][rank]+' '+noun)
        if len(names)<2:
            continue
        owners={j:j for j in names}
        cache_idx={i:next(j for j,ref in enumerate(objects) if ref is o) for i,o in enumerate(cache['objects'])}
        local=cache['legacy'][r['id']]
        parts={}
        for cand in sorted(local['candidates'],key=lambda z:-z['score']):
            owner_id=cache_idx.get(local['owners'][cand['owner_index']])
            if owner_id not in names or cand['score']<.65 or not cand.get('anatomy'):
                continue
            term=observed_part(cand,objects[owner_id]['category'])
            if term is None:
                continue
            parts.setdefault((owner_id,term),cand)
        if parts:
            depth,focal=inp.depth(r['image_sha256'])
            for (owner_id,term),cand in parts.items():
                obs=project_box(depth,focal,cand['box'])
                if obs and obs['n_inliers']>=4:
                    idx=len(objects)
                    names[idx]=term+' of the '+names[owner_id]
                    owners[idx]=owner_id
                    objects.append(dict(**obs,box=cand['box'],score=cand['score']))
        local_counts=Counter()
        for j,ref in enumerate(objects[:len(cache['objects'])]):
            if j not in names or (ref['fusion']['kappa_fuse'] or 0)<1.2:
                continue
            targets=[i for i in names if owners[i]!=j and disjoint(ref['box'],objects[owners[i]]['box'])]
            for a in targets:
                for rel in relations:
                    if counts[rel]>=225 or local_counts[rel]>=3:
                        continue
                    pairs=([[a]] if rel in ('REL_LR','REL_VIS') else
                           [[a,b] for b in targets if b>a and disjoint(objects[a]['box'],objects[b]['box'])])
                    for ids in pairs:
                        if counts[rel]>=225 or local_counts[rel]>=3:
                            break
                        refname=names[j]
                        terms=[names[k] for k in ids]
                        if rel=='REL_LR':
                            opts=['left','right']
                            q=f"From the {refname}'s perspective, is the {terms[0]} on its left or its right?"
                        elif rel=='REL_VIS':
                            opts=['yes','no']
                            q=f"From the {refname}'s perspective, is the {terms[0]} in front of it?"
                        else:
                            opts=terms.copy()
                            q=(f"Which target is closer to the {refname}?" if rel=='REL_CLOSER' else
                               f"Which target is the {refname} facing towards?")
                        row=dict(id=r['id']+'-reverse',benchmark='Synthetic',subset='intrinsic',options=opts,question=q,
                                 geometry_query=dict(frame='F_ALLO',relation=rel,ref_entity=refname,target_entities=tuple(terms)))
                        fs=[dict(legacy={},objects=[ref,*[objects[k] for k in ids]],
                                 detections={name:[idx] for idx,name in enumerate([refname,*terms])})]
                        clean=layout(row,fs)
                        if clean.geometric_index is None or clean.m_proj<math.erf(2.5/math.sqrt(2)):
                            continue
                        key=r['id']+'-entity-v2-'+rel+'-'+'-'.join(map(str,[j,*ids]))
                        kind='clean'
                        view=clean
                        if rng.random()<.30:
                            kind=rng.choice(['azimuth_flip','narrow_wedge']+
                                            (['depth_swap'] if rel in ('REL_CLOSER','REL_VIS') else []))
                            trial=fault(row,fs,kind)
                            if trial is None or trial.image.tobytes()==clean.image.tobytes():
                                kind='clean'
                            else:
                                view=trial
                        item=emit(run,r,key,row,view,kind,'F_ALLO',rel)
                        item.update(fold=f['fold'],source_group=f['source_group'],source_id=f['id'])
                        rows.append(item)
                        labels[key]=clean.geometric_index
                        counts[rel]+=1
                        local_counts[rel]+=1
    if len(labels)!=len(rows) or not 4000<=len(rows)<=4600:
        raise ValueError('final corpus population')
    files={'train_release.json':save_new(run/'train_release.json',rows),
           'labels_release.json':save_new(run/'labels_release.json',labels)}
    save_new(run/'corpus_release.json',dict(files=files,rows=len(rows),
             relations=dict(Counter(r['frame']+'/'+r['relation'] for r in rows)),
             conditions=dict(Counter(r['kind'] for r in rows)),evidence_verified=False,
             native_questions=2247,eval_questions=9905,pixel_overlap=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--blind',action='store_true')
    parser.add_argument('--balance-only',action='store_true')
    args=parser.parse_args()
    if not args.balance_only:
        build(args.run,args.blind)
    if not args.blind:
        balance(args.run)
