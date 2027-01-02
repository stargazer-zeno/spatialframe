"""Paired score, actor-location and coverage statistics for mq203_score."""
import numpy as np
from mq180_stats import uncertainty
from mq198_stats import totals
from mq200_stats import metrics
from mq203_lock import require,same,HEADS,BASE,ROUTES

PAIRS = dict(all_action=(1,0),valid_action=(4,3),all_center=(2,0),valid_center=(5,3),
             filter_largest=(3,0),filter_action=(4,1),filter_center=(5,2),action_center=(4,5))


def contrast(x,base):
    """Uncertainty uses subject means, keeping all five paired moments."""
    d = np.asarray(x,int)-np.asarray(base,int)
    require(d.shape==(65,) and np.isin(d,[-2,-1,0,1,2]).all(),"contrast")
    k = d.reshape(13,5).sum(1)
    return dict(total=int(d.sum()),macro_pp=float(k.mean()*20),person=k.tolist(),
                uncertainty=uncertainty(20.*k))


def transition(before,after):
    require(before.shape==after.shape and before.dtype==after.dtype==bool,"events")
    return dict(before=int(before.sum()),after=int(after.sum()),
                gain=int((after&~before).sum()),loss=int((before&~after).sum()))


def switch(ids,other,f,g):
    chosen = (ids>0)&(other>0)
    return dict(changed=int((ids!=other).sum()),switched=int((chosen&(ids!=other)).sum()),
                dropped=int(((ids==0)&(other>0)).sum()),added=int(((ids>0)&(other==0)).sum()),
                repaired=int(((g==-1)&(f==1)).sum()),lost=int(((g==1)&(f==-1)).sum()),
                formerly_aligned_now_unknown=int(((g==1)&(f==0)).sum()),
                unknown_to_aligned=int(((g==0)&(f==1)).sum()))


def locations(flags):
    pairs = flags.reshape(-1,2)
    return dict(aligned=int((flags==1).sum()),conflict=int((flags==-1).sum()),
                unknown=int((flags==0).sum()),both=int((pairs==1).all(1).sum()),
                any_conflict=int((pairs==-1).any(1).sum()),
                uncertain_pairs=int(((pairs==0).any(1)&(pairs!=-1).all(1)).sum()))


def recovery(p,y):
    require(p.shape==(6,65,2) and y.shape==(65,2),"directions")
    ready = (p!=0).all(2)
    correct = (p==y).all(2)
    missing = ~ready[1]
    common = ready[0]&ready[1]
    rec = ready[4]&missing
    out = dict(incomplete=int(missing.sum()),restored=int(rec.sum()),
               restored_correct=int(correct[4,rec].sum()),restored_wrong=int((~correct[4,rec]).sum()),
               unresolved=int((missing&~ready[4]).sum()),common=int(common.sum()),
               common_changed=[int((p[k,common]!=p[k+3,common]).any(1).sum()) for k in (0,1)])
    for name,mask in (("missing",missing),("joint",common)):
        out[name] = {key:totals(p[k,mask],y[mask]) for k,key in enumerate(ROUTES)}
    return out


def summarize(a,flags,y,h):
    same(h,np.repeat(np.arange(13),5))
    require(flags.shape==(6,130) and np.isin(flags,[-1,0,1]).all(),"location flags")
    z = a["pred"].reshape(6,65,2,3)
    hit = (z==y).all(2)
    good = (flags==1).reshape(6,65,2).all(2)
    bound = hit&good[:,:,None]
    table,comp = {},{}
    for i,name in enumerate(ROUTES):
        heads = {}
        for j,head in enumerate(HEADS):
            heads[head] = dict(**totals(z[i,:,:,j],y[:,:,j]),bound=int(bound[i,:,j].sum()),
                               person=hit[i,:,j].reshape(13,5).sum(1).tolist())
        table[name] = dict(location=locations(flags[i]),heads=heads)
    for name,(i,b) in PAIRS.items():
        heads = {}
        for j,head in enumerate(HEADS):
            c = metrics(z[i,:,:,j],z[b,:,:,j],y[:,:,j],h,name=="valid_action" and head=="B")
            c["bound_change"] = transition(bound[b,:,j],bound[i,:,j])
            heads[head] = c
        comp[name] = dict(heads=heads,selection=switch(a["ids"][i],a["ids"][b],flags[i],flags[b]),
                          alignment=transition(good[b],good[i]))
    d = hit.astype(int)
    diff = {head:contrast(d[4,:,j]-d[3,:,j],d[1,:,j]-d[0,:,j]) for j,head in enumerate(HEADS)}
    main = contrast(hit[4,:,1],hit[3,:,1])
    primary = comp["valid_action"]["heads"]["B"]
    same(main["total"],primary["gain"]-primary["loss"])
    np.testing.assert_allclose(main["macro_pp"],primary["macro_pp"])
    usable = a["valid"][:3]
    changed = a["ids"][:3]!=a["ids"][3:]
    retained = {name:dict(previous_valid=int(usable[i].sum()),
            changed_valid=int((usable[i]&changed[i]).sum()),
            unusable_now_usable=int((~usable[i]&a["valid"][i+3]).sum()))
            for i,name in enumerate(BASE)}
    result = dict(table=table,comparisons=comp,main=main,interaction=diff,
                  old_support=recovery(z[:,:,:,1],y[:,:,1]),selection=retained,
                  primary_bound=contrast(bound[4,:,1],bound[3,:,1]),
                  primary_location=contrast(good[4],good[3]))
    return result,dict(hit=hit,bound=bound,flags=flags,y=y)
