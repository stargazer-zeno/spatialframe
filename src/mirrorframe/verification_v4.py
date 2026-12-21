"""Hypotheses and acquisition scores for the S2 development replay.

Called by v4_s2_replay. Build an answer distribution from public query geometry
alone. Observation likelihoods for the detector and heading rechecks are fixed
heuristics, not learned calibration. No benchmark tags, IDs or labels.
"""
from dataclasses import dataclass
import math

import numpy as np


def norm(v):
    a=np.asarray(v,dtype=float)
    if a.ndim!=1 or not np.isfinite(a).all() or (a<0).any() or a.sum()<=0:
        raise ValueError('invalid mass')
    return a/a.sum()


def entropy(p):
    p=np.asarray(p,float)
    p=p[p>0]
    return float(-p@np.log2(p))


def binary_channel(bit,reliability=.8):
    """Model a noisy check with an optional uninformative outcome (-1 state)."""
    z=np.asarray(bit)
    p=np.where(z<0,.5,np.where(z==1,reliability,1-reliability))
    return np.stack([1-p,p],axis=1)


def categorical_channel(index,n,reliability=.8):
    return reliability*np.eye(n)[index]+(1-reliability)/n


def gain(weights,answer_p,channel):
    """Conditional mutual information I(answer; future observation | query)."""
    w=norm(weights)
    a=np.asarray(answer_p,float)
    c=np.asarray(channel,float)
    if a.shape!=w.shape or (a<0).any() or (a>1).any() or c.shape[0]!=len(w) or (c<0).any() or not np.allclose(c.sum(1),1):
        raise ValueError('bad answer or channel')
    joint=np.stack([(w*(1-a))@c,(w*a)@c])
    return max(0.,entropy(joint.sum(0))+entropy(joint.sum(1))-entropy(joint.ravel()))


def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h
    return w*h/union if union>0 else 0.


def projection(a,b,relation,theta):
    """Return option index and absolute first-order Gaussian sign margin."""
    c,s=math.cos(theta),math.sin(theta)
    axes=np.array([[-c,0,s],[-s,0,-c]])
    x,y=axes@np.subtract(b['p'],a['p'])
    if relation not in ('REL_LR','REL_VIS'):
        raise ValueError(relation)
    axis=int(relation=='REL_VIS')
    var=axes[axis]**2 @ (np.square(a['sigma_p'])+np.square(b['sigma_p']))
    var+=((x if axis else y)*a['fusion']['sigma_theta'])**2
    margin=math.erf(abs(y if axis else x)/max(math.sqrt(2*var),1e-10))
    return int(y<0 if axis else x>0),margin


def positive_mass(oa,angle):
    """Mass in the semicircle centered on the fused orientation."""
    p=norm(oa['p_oa'])
    if len(p)!=360:
        raise ValueError('bad orientation histogram')
    cosine=np.cos(np.deg2rad(np.arange(360))-angle)
    return float(np.clip(p[cosine>1e-10].sum()+.5*p[abs(cosine)<=1e-10].sum(),.5,.995))


def majority(values,weights):
    p=float(norm(weights)@np.asarray(values))
    return int(p>.5) if abs(p-.5)>1e-12 else int(values[0])


@dataclass
class Posterior:
    weights: np.ndarray
    answer: np.ndarray
    channels: dict
    first: int

    def decide(self,evidence=()):
        w=self.weights.copy()
        for action,observation in evidence:
            c=self.channels[action]
            w=norm(w*(c@norm(observation)))
        p=float(w@self.answer)
        choice=int(p>.5) if abs(p-.5)>1e-12 else self.first
        return choice,p,w

    def information(self,evidence=()):
        _,_,w=self.decide(evidence)
        return {k:gain(w,self.answer,v) for k,v in self.channels.items() if k not in dict(evidence)}


def hypotheses(pairs,objects,relation):
    """Top three proposals per role were ranked by the extractor. At most 8 states."""
    if not pairs:
        return None
    selected=pairs[:4]
    lead=selected[0][0]
    weights=[]
    answers=[]
    directions=[]
    entities=[]
    for rank,(i,j,expected,detection) in enumerate(selected):
        a,b=objects[str(i)],objects[str(j)]
        theta=a['fusion']['mu_fuse']
        mass=positive_mass(a['oa'],theta)
        for flip,prior in enumerate([mass,1-mass]):
            choice,margin=projection(a,b,relation,theta+flip*math.pi)
            if not flip and choice!=expected:
                raise ValueError('original projection mismatch')
            weights.append(max(detection,1e-9)**2*prior)
            answers.append(.5+(choice-.5)*margin)
            directions.append(flip if i==lead else -1)
            entities.append(rank)
    channels={}
    if len(selected)>1:
        channels['joint']=categorical_channel(entities,len(selected))
    channels['mirror']=binary_channel(directions)
    return Posterior(norm(weights),np.asarray(answers),channels,pairs[0][2])


def visual_evidence(action,measurement,pairs,objects):
    """Read exactly one new observation. Do not change proposal coordinates."""
    lead=objects[str(pairs[0][0])]
    if action=='joint':
        def support(k,role):
            box=objects[str(k)]['box']
            return .02+max((o['score']*iou(box,o['box']) for o in measurement[role]),default=0.)
        return norm([(support(i,0)*support(j,1))**2 for i,j,_,_ in pairs[:4]])
    if action=='mirror':
        # Reflection reverses image-left/right, preserving front/back.
        center=-lead['fusion']['mu_fuse']
        p=norm(measurement['p_oa'])
        cosine=np.cos(np.deg2rad(np.arange(360))-center)
        agrees=float(p[cosine>1e-10].sum()+.5*p[abs(cosine)<=1e-10].sum())
        return norm([agrees,max(0.,1-agrees)])
    raise ValueError(action)


def allocate(indices,priorities,budget):
    """Stable, outcome-independent top-k allocation for a single probe type."""
    if not 0<=budget<=len(indices):
        raise ValueError('infeasible quota')
    return set(sorted(indices,key=lambda i:-priorities[i])[:budget])
