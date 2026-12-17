"""Public geometry, semantic alignment and masked S3 policies for training and lazy inference.

The S3 runner supplies public questions, 2D observations and aligned expert rotations.
All policy slots are canonical; outputs map back through semantic_order.
"""
import math
import re
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .spatial_grammar_v3 import parse_spatial_query

FRAMES=('F_BODY','F_CAM','F_ALLO','F_XVIEW')
RELATIONS=('REL_CHIRALITY','REL_LR','REL_UD','REL_CLOSER','REL_VIS','REL_FACING','REL_XVIEW')
FLAGS=('missing_entity','multi_instance_ambiguous','unsupported_predicate','narrow_wedge','high_orient_entropy')
INVALID=set(FLAGS[:3])


def normalized(text):
    text=unicodedata.normalize('NFKC',text)
    return ' '.join(re.sub(r'^\s*[A-Z][.)]\s*','',text).casefold().split())


def semantic_order(options):
    keys=list(map(normalized,options))
    if len(set(keys))!=len(keys):
        raise ValueError('indistinguishable option texts')
    return np.argsort(keys,kind='stable')


def center(box):
    a=np.asarray(box,dtype=float)
    return (a[:2]+a[2:])/2


def kinematic_2d_operator(row,frames,spec=None):
    """Use only pixel observations. Detection-name indices identify queried 2D boxes."""
    spec=spec or parse_spatial_query(row)
    missing=(None,0.,('missing_entity',))
    ambiguous=(None,0.,('multi_instance_ambiguous',))
    if spec.frame!='F_BODY' and (spec.frame,spec.relation) not in [('F_CAM','REL_LR'),('F_CAM','REL_UD')]:
        return None,0.,('requires_3d',)
    if not frames:
        return missing
    cache=frames[0]
    opts=list(map(normalized,row['options']))
    local=cache.get('legacy',{}).get(row['id'])
    def result(word,delta,scale):
        if word not in opts:
            return None,0.,('unsupported_predicate',)
        margin=math.tanh(abs(delta)/max(1.,scale))
        return opts.index(word),margin,(('clean',) if margin>=.5 else ('narrow_wedge',))
    if local is not None:
        if not local['scores']:
            return missing
        best=int(np.argmax(local['scores']))
        cand=local['candidates'][best]
        if any(c['owner_index']!=cand['owner_index'] and local['scores'][best]-s<.25
               for c,s in zip(local['candidates'],local['scores'])):
            return ambiguous
        point=center(cand['box'])
        if spec.frame=='F_CAM':
            offset=point[0]-cache['size'][0]/2
            return result('right' if offset>0 else 'left',offset,.04*cache['size'][0])
        owner=local['owners'][cand['owner_index']]
        if owner is None:
            return missing
        pts=np.asarray(cache['objects'][owner]['landmarks'],dtype=float)
        if pts.ndim!=2 or len(pts)<17:
            return missing
        # The frozen S1 detector emits AP-10K (17 points) or RTMW (133 points).
        animal=len(pts)==17
        joints=pts[[5,8,11,14] if animal else [5,6,11,12]]
        if np.min(joints[:,2])<.3:
            return missing
        left,right=joints[[0,2],:2].mean(0),joints[[1,3],:2].mean(0)
        longitudinal=joints[:2,:2].mean(0)-joints[2:,:2].mean(0)
        length=np.linalg.norm(longitudinal)
        if length<1:
            return missing
        transverse=np.array([-longitudinal[1],longitudinal[0]])/length
        polarity=np.dot(left-right,transverse)
        norm=abs(polarity)
        if norm<1:
            return missing
        delta=np.dot(point-(left+right)/2,transverse)*np.sign(polarity)
        side='left' if delta>=0 else 'right'
        scale=max(1.,norm*.2)
        if any('hind' in o or 'front' in o for o in opts):
            distances=[]
            for branch in (pts[5:11],pts[11:17]):
                visible=branch[branch[:,2]>=.3,:2]
                if not len(visible):
                    return missing
                distances.append(np.linalg.norm(visible-point,axis=1).min())
            side+=' front' if distances[0]<=distances[1] else ' hind'
            delta=min(abs(delta),abs(distances[0]-distances[1]))
        return result(side,delta,scale)
    if spec.frame=='F_BODY' or len(spec.target_entities)!=1:
        return missing
    names=[spec.target_entities[0]]
    if spec.ref_entity not in (None,'camera','image centerline'):
        names.append(spec.ref_entity)
    boxes=[]
    for name in names:
        ids=cache['detections'].get(name,[])
        if not ids:
            return missing
        if len(ids)>1:
            return ambiguous
        boxes.append(np.asarray(cache['objects'][ids[0]]['box']))
    axis=int(spec.relation=='REL_UD')
    origin=center(boxes[1]) if len(boxes)>1 else np.asarray(cache['size'])/2
    delta=(center(boxes[0])-origin)[axis]
    word=(('left','right'),('above','below'))[axis][int(delta>0)]
    if set(opts)=={'yes','no'}:
        positive=any(x in spec.predicate for x in ('right','below','under','beneath'))
        word='yes' if positive==(delta>0) else 'no'
    return result(word,delta,.1*max(b[axis+2]-b[axis] for b in boxes))


def valid(g,flags,tier):
    return g is not None and not INVALID.intersection(flags) and (tier==2 or 'requires_3d' not in flags)


def certain(g,m,flags,tier,tau):
    allowed=tuple(flags)==('clean',) if tier==1 else not {'narrow_wedge','high_orient_entropy'}.intersection(flags)
    return bool(valid(g,flags,tier) and allowed and m>=tau)


def short_circuit(raw,geo,frame,tau):
    g,m,flags=geo
    winner=int(np.argmax(raw))
    if certain(g,m,flags,2,tau) and winner==g:
        return g
    if frame!='F_BODY' and not valid(g,flags,2):
        return winner
    return None


def mask(raw,dual,geo,frame,tier,tau,unanimous):
    g,m,flags=geo
    y=int(np.argmax(raw))
    options=np.ones(len(raw),dtype=bool)
    if not valid(g,flags,tier):
        if tier==2 and frame=='F_BODY':
            return options
        slots=[y]
    elif certain(g,m,flags,tier,tau):
        slots=[g]
        if y!=g:
            gap=raw[y]-raw[g]
            if tier==1:
                veto=gap>=.65
            else:
                veto=(unanimous==1 and gap>=.65) or (np.argmax(dual)==y and min(gap,dual[y]-dual[g])>=.05)
            if veto:
                slots.append(y)
    else:
        return options
    options[:]=False
    options[slots]=True
    return options


def cyclic(logits,temperature):
    z=np.asarray(logits,dtype=np.float64)/temperature
    p=np.exp(z-z.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    return np.stack([np.roll(v,s) for s,v in enumerate(p)])


def pre_observation(row,raw_rows,kmax):
    """Build the route input using only the public question and original RGB scores."""
    order=semantic_order(row['options'])
    n=len(order)
    rr=np.asarray(raw_rows,dtype=np.float64)[:,order]
    if rr.shape!=(n,n) or not np.isfinite(rr).all() or np.any(rr<0) or not np.allclose(rr.sum(1),1.,atol=1e-6):
        raise ValueError('invalid original RGB probabilities')
    raw=rr.mean(0)
    y=int(np.argmax(raw))
    unanimous=np.mean(rr.argmax(1)==y)
    ctx=[float(row['frame']==f) for f in FRAMES]+[float(row['relation']==r) for r in RELATIONS]
    q=row['question'].lower()
    pre=[-np.dot(raw,np.log(raw.clip(1e-30)))/np.log(n),raw[y]-np.partition(raw,-2)[-2],
         unanimous,rr.std(0).mean(),n/kmax,*ctx,*[float(t in q) for t in ('camera','perspective','box','which','left','right')]]
    return order,raw,y,unanimous,ctx,pre


def post_observation(raw,y,ctx,geo,tier,tau,dual1=None,dual2=None):
    g,m,flags=geo
    ok=valid(g,flags,tier)
    lock=certain(g,m,flags,tier,tau)
    rows=[]
    for i in range(len(raw)):
        extra=[] if tier==1 else [dual1[i],dual2[i],float(i==dual1.argmax()),*[float(f in flags) for f in FLAGS]]
        rows.append([raw[i],float(i==y),float(i==g),m,float(ok),float(lock),*extra,*ctx])
    return rows


def features(row,raw_rows,dual_logits,geo2,kmax,tau):
    order,raw,y,unanimous,ctx,pre=pre_observation(row,raw_rows,kmax)
    n=len(order)
    inv=np.argsort(order)
    d1=cyclic(dual_logits,1.).mean(0)[order]
    d2=cyclic(dual_logits,2.5).mean(0)[order]
    if np.shape(dual_logits)!=(n,n) or not np.isfinite(d1).all():
        raise ValueError('invalid dual logits')
    data=dict(pre=pre,raw=y,clean=row['kind']=='clean',order=np.pad(order,(0,kmax-n),constant_values=-1))
    for tier,(g,m,flags) in enumerate([geo2,(row['proposal'],row['margin'],row['flags'])],1):
        g=int(inv[g]) if g is not None else None
        geom=(g,m,flags)
        ok=valid(g,flags,tier)
        active=mask(raw,d1,geom,row['frame'],tier,tau,unanimous)
        rows=post_observation(raw,y,ctx,geom,tier,tau,d1,d2)
        data['post'+str(tier)]=np.pad(rows,((0,kmax-n),(0,0)))
        data['mask'+str(tier)]=np.pad(active,(0,kmax-n))
        data['g'+str(tier)]=g if ok else -1
        if tier==2:
            exit_slot=short_circuit(raw,geom,row['frame'],tau)
            data['exit']=exit_slot if exit_slot is not None else -1
    return data


class Policy(nn.Module):
    def __init__(self,data):
        super().__init__()
        def head(key,width,outputs):
            return nn.Sequential(nn.Linear(data[key].shape[-1],width),nn.Tanh(),nn.Linear(width,outputs))
        self.route=head('pre',16,3)
        self.heads=nn.ModuleList([head('post1',24,1),head('post2',24,1)])

    def answer(self,d,tier,index):
        scores=self.heads[tier-1](d['post'+str(tier)][index]).squeeze(-1)
        return scores.masked_fill(~d['mask'+str(tier)][index],-1e9)


def objective(model,d,y,method,cost):
    route=model.route(d['pre'])
    logits=[model.answer(d,t,slice(None)) for t in (1,2)]
    costs=torch.stack([torch.zeros_like(y),torch.full_like(y,.25,dtype=torch.float),
                       torch.where(d['exit']>=0,.6,1.)],1)
    skip=(d['raw']==y).float()
    if method=='CE':
        hits=torch.stack([skip,*[(z.argmax(1)==y).float() for z in logits]],1)
        oracle=(hits-cost*costs).argmax(1)
        answer=sum((F.cross_entropy(z,y,reduction='none')*d['mask'+str(i+1)].gather(1,y[:,None]).flatten()).mean()
                   for i,z in enumerate(logits))
        return answer+F.cross_entropy(route,oracle)
    utility=[skip]
    for t,z in enumerate(logits,1):
        p=z.softmax(1)
        hit=p.gather(1,y[:,None]).flatten()
        anchor=(d['clean'] & (d['g'+str(t)]==y)) | (~d['clean'] & (d['g'+str(t)]!=y) & (d['raw']==y))
        allowed=d['mask'+str(t)].float()
        uniform=allowed/allowed.sum(1,keepdim=True)
        # Anchor the answer distribution to the available frozen visual expert.
        # Mixing on the legal support also covers a singleton with zero expert mass.
        prior=d['post'+str(t)][:,:,0 if t==1 else 6]
        ref=(.9*prior+.1*uniform)*allowed
        ref=ref/ref.sum(1,keepdim=True)
        kl=(p*(z.log_softmax(1)-ref.clamp_min(1e-20).log())).sum(1)
        utility.append(hit-.5*anchor*(1-hit)-.025*kl)
    pi=route.softmax(1)
    return (-(pi*(torch.stack(utility,1)-cost*costs)).sum(1)+.025*(pi*(route.log_softmax(1)+math.log(3))).sum(1)).mean()


@torch.no_grad()
def predict(model,data,bias,early=True):
    route=model.route(data['pre'])-torch.tensor([0.,.25*bias,bias])
    actions=route.argmax(1)
    result=data['raw'].clone()
    exits=(actions==2)&(data['exit']>=0) if early else torch.zeros_like(actions,dtype=torch.bool)
    result[exits]=data['exit'][exits]
    for tier in (1,2):
        indices=(actions==tier)&~exits
        if indices.any():
            result[indices]=model.answer(data,tier,indices).argmax(1)
    cents=torch.where(actions==0,0,torch.where(actions==1,25,torch.where(exits,60,100)))
    cost=cents.double()/100
    return data['order'].gather(1,result[:,None]).flatten().numpy(),actions.numpy(),exits.numpy(),cost.numpy()

@torch.no_grad()
def route_question(net,row,raw_rows,kmax,tau,bias,observe2,observe3,dual_forward,early=True):
    """Execute one question lazily. Callbacks acquire tools or run the posterior VLM."""
    order,raw,y,unanimous,ctx,pre=pre_observation(row,raw_rows,kmax)
    route=net.route(torch.tensor(pre,dtype=torch.float32))-torch.tensor([0.,.25*bias,bias])
    tier=int(route.argmax())
    if tier==0:
        return int(order[y]),tier,False,0
    g,m,flags=(observe2 if tier==1 else observe3)()
    geom=(int(np.argsort(order)[g]) if g is not None else None,m,flags)
    if tier==2 and early:
        slot=short_circuit(raw,geom,row['frame'],tau)
        if slot is not None:
            return int(order[slot]),tier,True,60
    dual1=dual2=None
    if tier==2:
        logits=dual_forward()
        dual1,dual2=[cyclic(logits,t).mean(0)[order] for t in (1.,2.5)]
    active=mask(raw,dual1,geom,row['frame'],tier,tau,unanimous)
    post=post_observation(raw,y,ctx,geom,tier,tau,dual1,dual2)
    scores=net.heads[tier-1](torch.tensor(post,dtype=torch.float32)).flatten()
    slot=int(scores.masked_fill(~torch.tensor(active),-1e9).argmax())
    return int(order[slot]),tier,False,25 if tier==1 else 100
