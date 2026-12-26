"""Clustered MQ17 diagnostics for mq17_score. Inputs are per-view side margins.

The last two axes in a perturbation array are masked candidate and prompt.
Only the GigaHands prompt axis denotes a target. MirrorQA changes answer order.
"""
from collections import defaultdict

import numpy as np
from mq17_data import SEED, check

DRAWS = 10000


class Sample:
    """Bootstrap whole prompts by question count or whole people by equal weight."""
    def __init__(self, labels, people=False):
        _, self.index, n = np.unique(labels, return_inverse=True, return_counts=True)
        self.n = len(n)
        self.counts = n
        w = np.random.default_rng(SEED).multinomial(self.n, np.full(self.n, 1/self.n), size=DRAWS)
        self.weights = w / (self.n if people else (w @ n)[:, None])
        self.people = people

    def summary(self, x):
        check(x.shape == self.index.shape and np.isfinite(x).all(), 'invalid effect')
        sums = np.bincount(self.index, weights=x)
        u = sums / self.counts if self.people else sums
        observed = u.mean() if self.people else x.mean()
        return dict(mean=float(observed), ci=np.percentile(self.weights @ u, [2.5,97.5]).tolist(),
                    positive_clusters=int((sums > 0).sum()))


def contrast(a):
    """Mean diagonal minus mean off-diagonal per image."""
    return (a[:,0,0]+a[:,1,1]-a[:,0,1]-a[:,1,0])/2


def mirror_effect(base, masked, ref, y, groups, assignment, checked_target):
    """Use both anonymous candidates before considering an inferred target."""
    sample = Sample(groups)
    sign = y[:,None,None]
    margin = (ref-masked)*sign
    correct = ((masked*sign)>0).all(axis=2)
    correct_ref = ((ref*sign)>0).all(axis=2)
    per_hand = margin.mean(axis=2)
    out = dict(n=len(y), clusters=sample.n, signed=sample.summary(per_hand.mean(axis=1)),
               each_order=[sample.summary(margin[:,:,j].mean(1)) for j in range(2)],
               clean_both=int((base*y[:,None]>0).all(axis=1).sum()),
               masked_both=int(correct.sum()), ref_both=int(correct_ref.sum()),
               accuracy_loss_pp=sample.summary(100*(correct_ref.mean(1)-correct.mean(1))),
               changed=sample.summary((np.abs(masked-base[:,None,:]) -
                                       np.abs(ref-base[:,None,:])).mean(axis=(1,2))))
    def difference(target):
        i = np.flatnonzero(target>=0)
        if not len(i):
            return None
        j = target[i]
        ret = Sample(groups[i]).summary(per_hand[i,j]-per_hand[i,1-j])
        ret.update(n=len(i), target_loss=float(per_hand[i,j].mean()),
                   other_loss=float(per_hand[i,1-j].mean()))
        return ret
    out['proxy'] = difference(assignment)
    out['assisted'] = difference(checked_target)
    return out


def collect(values, ids, part):
    base = np.array([values[i]['original'] for i in ids])
    def masks(mid):
        return np.array([[values[i][part+mid+str(j)] for j in (0,1)] for i in ids])
    return base, masks(''), masks('_ref')


def mirror(values, y, groups, assignment, checked_target, arm, disjoint):
    byset = {}
    selectors = dict(hand=np.ones(len(y),dtype=bool), arm=arm, separate=disjoint)
    for key, use in selectors.items():
        ids = np.flatnonzero(use)
        args = [v[ids] for v in (y,groups,assignment,checked_target)]
        hand = collect(values,ids,'hand')
        byset[key] = dict(hand=mirror_effect(*hand,*args))
        if key!='hand':
            forearm = collect(values,ids,'arm')
            byset[key]['arm'] = mirror_effect(*forearm,*args)
            diff = (forearm[2]-forearm[1])-(hand[2]-hand[1])
            byset[key]['arm_minus_hand'] = Sample(groups[ids]).summary(diff.mean((1,2))*y[ids])
    return byset


def block_pairs(meta, fixed):
    """Match natural reversals, never use predictions to choose a match."""
    buckets = defaultdict(list)
    for i,r in enumerate(meta):
        group = (r['session'],r['seq'],r['camera'] if fixed else r['frame'])
        buckets[group].append(i)
    pairs = []
    mixed = defaultdict(set)
    for key,ids in buckets.items():
        if fixed:
            pools = [sorted([i for i in ids if meta[i]['left']==side],key=lambda i:meta[i]['frame'])
                     for side in (0,1)]
            check(len(pools[0])==len(pools[1]), 'fixed imbalance')
            pairs.extend(zip(*pools))
        else:
            check(len(ids)==2, 'unpaired image')
            a,b = sorted(ids,key=lambda i:meta[i]['camera'])
            check(meta[a]['camera']!=meta[b]['camera'] and meta[a]['left']!=meta[b]['left']
                  and meta[a]['lag_us']==meta[b]['lag_us']<=3000, 'invalid synchronized pair')
            pairs.append((a,b))
            mixed[key[:2]+(meta[a]['camera'],meta[b]['camera'])].add(meta[a]['left'])
    check(len(pairs)*2==len(meta), 'pair count')
    varied = [len(mixed[tuple(meta[a][k] for k in ('session','seq','camera'))+
                        (meta[b]['camera'],)])==2 for a,b in pairs] if not fixed else []
    return np.array(pairs), np.array(varied,dtype=bool)


def pairing(correct, pairs):
    a,b = pairs.T
    # Different horizontal order in the other frame, same anatomical target.
    hit = correct[a] & correct[b,::-1]
    return dict(pairs=len(pairs), same_hand_both=int(hit.sum()),
                same_hand_neither=int((~correct[a] & ~correct[b,::-1]).sum()), all_four=int(hit.all(1).sum()))


def view_effects(base, real, ref, y):
    """Keep the signed common shift and target-dependent sensitivity distinct."""
    d = ref-real
    loss = d*y[:,None,:]
    signed = contrast(loss)
    common = y[:,0]*(d[:,0].mean(1)-d[:,1].mean(1))
    check(np.allclose(signed, common, rtol=0, atol=1e-10),'signed identity')
    magnitude = np.abs(real-base[:,None,:])-np.abs(ref-base[:,None,:])
    return dict(signed=signed, absolute_interaction=contrast(magnitude),
                loss_both=loss.mean((1,2)), target=loss[:,[0,1],[0,1]].mean(1),
                other=loss[:,[0,1],[1,0]].mean(1))


def views(values, meta, fixed):
    left = np.array([r['left'] for r in meta])
    check(np.isin(left,[0,1]).all(), 'invalid left')
    y = np.where(np.arange(2)[None,:]==left[:,None], -1, 1)
    sample = Sample([r['session'] for r in meta], people=True)
    baseline,real,ref = collect(values, range(len(meta)), 'hand')
    pairs, mixed = block_pairs(meta,fixed)
    correct = baseline*y>0
    out = dict(n=len(meta), people=sample.n, both=int(correct.all(1).sum()),
               neither=int((~correct).all(1).sum()), single=int(correct.sum()), same=int((np.sign(baseline).prod(axis=1)>0).sum()),
               ties=int((baseline==0).sum()), paired=pairing(correct,pairs),
               effects={k:sample.summary(v) for k,v in view_effects(baseline,real,ref,y).items()})
    if not fixed:
        out['mixed'] = pairing(correct,pairs[mixed])
    for which, pos in [('target',[0,1]), ('other',[1,0])]:
        out[which] = dict(masked=int((real[:,pos,[0,1]]*y>0).sum()),
                          ref=int((ref[:,pos,[0,1]]*y>0).sum()))
    return out


def colors(data, y, groups):
    """Existing MQ8 decisions remapped from ring color to candidate index."""
    check(data.shape==(len(y),2,2) and np.all(data!=0),'marker scores')
    flip = (data[:,:,0]*data[:,:,1])<0
    action, identity = flip.T
    labels = (data[:,0]>0) ^ (data[:,1]>0)
    def summary(use):
        s = Sample(groups[use])
        return dict(n=int(use.sum()), action=int(action[use].sum()), identity=int(identity[use].sum()),
                    both=int((action & identity & use).sum()),
                    both_and_correct=int((action & identity & use & (labels[:,0]==(y>0))).sum()),
                    difference_pp=s.summary(100*(identity[use].astype(float)-action[use])))
    return dict(all=summary(np.ones(len(y),dtype=bool)), left=summary(y<0), right=summary(y>0))
