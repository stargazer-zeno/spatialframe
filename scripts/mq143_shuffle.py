"""After-the-fact option-set controls. No answer letters or inference.

python -B scripts/mq143_shuffle.py INPUT PIN NEW
Compare observed D8 feasibility to random re-pairing of direction questions.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq143_frames import DIRECTIONS, PLAN

SEED=20261229
REPS=20000
STEPS=tuple(f"{c}{j}" for c in "rm" for j in range(8))


def table():
    # Independent construction: rotation as a circular shift of the lookup
    # array, reflection by traversing that array in reverse from the front.
    ring=np.arange(8)
    maps=np.array([np.roll(ring,-offset)[idx] for idx in (ring,(-ring)%8)
                   for offset in range(8)])
    require(np.array_equal(np.sort(maps),np.tile(ring,(16,1))),"permutations")
    return maps


def grid(a,b):
    """Tensor over camera row, ego row, transformation. True denotes no overlap."""
    require(len(a)==len(b)>0 and all(len(set(x))==len(x)==4 for x in [*a,*b]),"pairs")
    bits=1<<np.arange(8)
    left=np.array([[DIRECTIONS.index(y) for y in row] for row in a])
    right=np.array([[DIRECTIONS.index(y) for y in row] for row in b])
    first=bits[table()[:,left]].sum(axis=2).T
    second=bits[right].sum(axis=1)
    return (first[:,None,:]&second[None,:,None])==0


def randomize(g,strata,rng,reps):
    groups=defaultdict(list)
    for i,k in enumerate(strata):
        groups[k].append(i)
    n=len(strata)
    require(g.shape==(n,n,16) and reps>0,"grid")
    index=np.arange(n)
    hist=Counter()
    moved=0
    for start in range(0,reps,500):
        b=min(500,reps-start)
        perm=np.tile(index,(b,1))
        for ids in groups.values():
            if len(ids)>1:
                perm[:,ids]=rng.permuted(perm[:,ids],axis=1)
        require(np.array_equal(np.sort(perm,axis=1),np.tile(index,(b,1))),"pairing")
        moved+=int((perm!=index).sum())
        any_miss=g[index,perm].any(axis=1)
        hist.update((~any_miss).sum(axis=1).tolist())
    return dict(blocks=len(groups),movable=sum(len(v) for v in groups.values() if len(v)>1),
                mean_moved=moved/reps,at_least_one=reps-hist[0],feasible_count=hist)


def main(src,pin,out):
    seal(src,pin)
    rows=defaultdict(list)
    for r in load(src/"roster.json"):
        rows[r["image"]].append(r)
    a,b,stems=[],[],[]
    for r in load(src/"groups.json"):
        if r.get("compatible") and r["verbs"]=="facing_facing":
            group=rows[r["image"]]
            x,=[v for v in group if "camera" in v["question"].lower()]
            y,=[v for v in group if "you facing" in v["question"].lower()]
            a.append(x["options"])
            b.append(y["options"])
            stems.append(y["question"])
    require(len(stems)==67,"fixed training subset")
    data=grid(a,b)
    actual=dict(zip(STEPS,data[np.arange(len(a)),np.arange(len(a))].sum(axis=0).tolist()))
    require(actual==load(src/"frames.json")["transforms"]["strict_facing"]["disjoint"],
            "independent comparison")
    streams=np.random.SeedSequence(SEED).spawn(2)
    stats=dict(n=len(a),steps=len(STEPS),seed=SEED,repetitions=REPS,
               generator="PCG64",numpy=np.__version__,observed=sum(v==0 for v in actual.values()))
    for name,labels,s in zip(("free","same_ego_text"),([0]*len(a),stems),streams,strict=True):
        stats[name]=randomize(data,labels,np.random.Generator(np.random.PCG64(s)),REPS)
    out.mkdir()
    dump(out/"shuffle.json",stats)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),input=pin,
         supplement=digest(PLAN.with_name("contrast.md")),files={"shuffle.json":digest(out/"shuffle.json")}))
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src",type=Path)
    parser.add_argument("pin")
    parser.add_argument("out",type=Path)
    main(**vars(parser.parse_args()))
