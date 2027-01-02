"""Summarize MQ182 single-view ambiguity and the cost of wrong local cues.

python -B scripts/mq182_stats.py PANEL PANEL_PIN WORLDS PIN NEW_DIR
Keep per-view masks private. Counts are paired by time, never fused across views.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from mq182_data import receipt, versions, read, SIZES, require, same, dump, digest, sign
from mq182_worlds import code

KEYS = ("none","left","right","both","swap","shift")
STATES = ("empty","excluded_wrong","excluded_right","excluded_open","retained_open","resolved")
NOISE = (0.,.05,.1,.2,.5)


def sources():
    return code()+[digest(Path(__file__))]


def cues(local,donor):
    """The donor is shared by cameras but the comparison is always within a view."""
    t = sign(local[:,:,0]).astype(np.int8)
    return dict(none=t*0,left=t*[1,0],right=t*[0,1],both=t,swap=t[...,::-1],shift=t[donor])


def classify(nonempty,retained,certain,correct):
    require((~retained|nonempty).all() and (~certain|nonempty).all() and
            (~(retained&certain)|correct).all(),"inconsistent status")
    return np.select([~nonempty,retained&certain,retained,~certain,correct],
                     [0,5,4,3,2],default=1).astype(np.int8)


def assess(vote,avail,local,bits):
    """One marker per surviving configuration. Ties never count as resolved."""
    keep = avail&((bits[:,:,None]==0)|(bits[:,:,None]==local)).all(-1)
    nonempty = keep.any(2)
    retained = keep[:,:,0]
    same_as_truth = vote==vote[:,:,:1]
    correct_axis = (same_as_truth|~keep[...,None]).all(2)
    positive = ((vote>0)|~keep[...,None]).all(2)
    negative = ((vote<0)|~keep[...,None]).all(2)
    certain_axis = nonempty[...,None]&(positive|negative)
    certain = certain_axis.all(-1)
    correct = correct_axis.all(-1)&certain
    state = classify(nonempty,retained,certain,correct)
    pair = classify(*[x.all(1) for x in (nonempty,retained,certain,correct)])
    return state,pair,certain_axis,keep


def ambiguity(v,raw):
    """All counterexamples are relative to a fixed, nonzero reference."""
    require((v[:,:,0]!=0).all() and raw["valid"][:,:,0].all(),"missing reference")
    opposed = (v*v[:,:,:1]<0)&raw["valid"][...,None]
    ties = (v==0)&raw["valid"][...,None]
    far = opposed&(abs(raw["margins"])>=100.)
    return dict(flip=opposed.any(2),tie=ties.any(2),far=far.any(2),
                shared=opposed.all(3).any(2),shared_far=far.all(3).any(2))


def frequency(state):
    return dict(zip(STATES,np.bincount(state.ravel(),minlength=6).tolist(),strict=True))


def count_patterns(v,keep):
    """Index ordered pairs from {-1,0,1}² in a bit set, including ties."""
    symbol = (3*(v[...,0]+1)+v[...,1]+1).astype(np.uint16)
    mask = np.bitwise_or.reduce((np.uint16(1)<<symbol)*keep,axis=-1)
    n = np.array([int(i).bit_count() for i in range(512)])[mask]
    return np.bincount(n.ravel(),minlength=5).tolist()


def errors(groups,mask,wrong,gap):
    """Conditional error comparison, restricted to subjects with both strata."""
    def cell(ix):
        return dict(n=int(ix.sum()),errors=int((wrong&ix).sum()))
    diffs = []
    for who in np.unique(groups):
        belong = groups[:,None]==who
        yes,no = belong&mask,belong&~mask
        if yes.any() and no.any():
            diffs.append(100*(wrong[yes].mean()-wrong[no].mean()))
    strata = {}
    for tag,take in (("all",np.ones_like(mask)),("under200",gap<200),("over_or_equal200",gap>=200)):
        strata[tag] = dict(ambiguous=cell(take&mask),fixed=cell(take&~mask))
    return dict(rates=strata,comparable=len(diffs),missing=len(set(groups))-len(diffs),
                mean_within_pp=float(np.mean(diffs)) if diffs else None,
                positive=int(sum(d>0 for d in diffs)))


def subject_effect(ids,before,after):
    rows = []
    for who in np.unique(ids):
        take = ids==who
        a,b = (int((s[take]==5).sum()) for s in (before,after))
        rows.append(dict(n=int(take.sum()),before=a,after=b,pp=100*(b-a)/int(take.sum())))
    diff = [r["pp"] for r in rows]
    return dict(macro_pp=float(np.mean(diff)),range_pp=[min(diff),max(diff)],people=rows,
                extra=int(sum(r["after"]-r["before"] for r in rows)))


def stress(v,raw,local):
    bits = local[:,:,0]
    active = (bits!=0).all((1,2))
    require(active.any(),"two complete legs")
    per_view = {}
    for pattern in itertools.product((1,-1),repeat=2):
        state = assess(v,raw["valid"],local,bits*pattern)[0]
        per_view[pattern] = state[active]
    table = np.zeros((5,6),int)
    for a,b in itertools.product(per_view,repeat=2):
        s = np.stack([per_view[a][:,0],per_view[b][:,1]],axis=1)
        pair = classify((s!=0).all(1),(s>=4).all(1),np.isin(s,[1,2,5]).all(1),np.isin(s,[2,5]).all(1))
        table[(a+b).count(-1)] += np.bincount(pair,minlength=6)
    n = int(active.sum())
    same(table.sum(1),np.array([1,4,6,4,1])*n)
    rates = []
    for p in NOISE:
        w = np.array([p**i*(1-p)**(4-i) for i in range(5)])
        mass = w@table/n
        np.testing.assert_allclose(mass.sum(),1.,atol=1e-12)
        rates.append(dict(bit_flip=p,retained_resolved=mass[5],definite_right=mass[2]+mass[5],
                          definite_wrong=mass[1],open=mass[3]+mass[4],empty=mass[0]))
    return dict(n=n,hamming_by_status=table.tolist(),expected=rates)


def summary(d,raw):
    v = sign(raw["margins"]).astype(np.int8)
    same(v[:,:,0],sign(d["target"]))
    local = sign(raw["local"]).astype(np.int8)
    bits = cues(raw["local"],d["donor"])
    alt = ambiguity(v,raw)
    states = {k:assess(v,raw["valid"],local,obs) for k,obs in bits.items()}
    uncertain = alt["flip"]|alt["tie"]
    same(~uncertain,states["none"][2])
    for k in ("left","right"):
        for j in (2,3):
            before,after = ("none","both") if j==2 else ("both","none")
            require(not (states[before][j]&~states[k][j]).any() and
                    not (states[k][j]&~states[after][j]).any(),"monotonicity")
    for k in KEYS[:4]:
        require((states[k][0]>=4).all(),"removed true pose")
    private = dict(view=np.stack([states[k][0] for k in KEYS],-1),
                   pair=np.stack([states[k][1] for k in KEYS],-1),uncertain=uncertain)
    table = {}
    wrong = d["pred"]!=v[:,:,0]
    for key,n in SIZES.items():
        take = d[key]
        require(take.sum()==n,"group")
        ids = d["subject"][take]
        sub = {name:a[take] for name,a in alt.items()}
        joint = uncertain[take]
        def per_view(x):
            return x.sum(0).tolist()
        geometry = dict(ambiguous=per_view(joint),both_axes=per_view(joint.all(-1)),
                        either_axis=per_view(joint.any(-1)),both_far=per_view(sub["far"].all(-1)),
                        **{k:per_view(a) for k,a in sub.items()})
        conditions = {}
        for k,(s,p,unique,keep) in states.items():
            changed = (bits[k]!=bits["both"])[take]
            conditions[k] = dict(pair=frequency(p[take]),view=[frequency(col) for col in s[take].T],
                changed_bits=int(changed.sum()),changed_views=int(changed.any(-1).sum()),
                changed_pairs=int(changed.any((1,2)).sum()),
                worlds=np.bincount(keep[take].sum(-1).ravel(),minlength=5).tolist(),
                patterns=count_patterns(v[take],keep[take]),unique_axes=per_view(unique[take]))
        effect = subject_effect(ids,states["none"][1][take],states["both"][1][take])
        error = {k:errors(ids,joint[:,:,j],wrong[take,:,j],abs(d["target"][take,:,j]))
                 for j,k in enumerate(("C","B"))}
        table[key] = dict(n=n,people=len(set(ids)),clips=len(set(d["clip"][take])),
                          missing_bits=int((bits["both"][take]==0).sum()),geometry=geometry,
                          conditions=conditions,effect=effect,errors=error)
    take = d["LR_reverse"]
    noise = stress(v[take],{k:a[take] for k,a in raw.items()},local[take])
    return dict(groups=table,status=STATES,noise=noise),private


def main(panel,pin,run,gpu,out):
    receipt(panel,pin,versions())
    require(receipt(run,gpu,code())["parent"]==pin,"parent")
    result,trace = summary(read(panel/"context.npz"),read(run/"trace.npz"))
    out.mkdir()
    np.savez(out/"status.npz",**trace)
    with (out/"results.json").open("x") as stream:
        print(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False),file=stream)
    dump(out/"seal.json",dict(panel=pin,gpu=gpu,code=sources(),
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    for key,x in result["groups"].items():
        print(key,x["n"],[x["conditions"][k]["pair"]["resolved"] for k in KEYS],x["effect"]["macro_pp"])
    print("score",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    p.add_argument("run",type=Path)
    p.add_argument("gpu")
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
