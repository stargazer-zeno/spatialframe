"""Train residual tool-request policies for 1/4/16/48 epochs and evaluate a fixed dev selection.

Run with a new NAS directory. Freeze both answer arms and the Agent comparator.
Use verified action-reward banks; replay sealed official inputs only after selection.
"""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import native_local_request_rl as local
import native_request_official as official
import native_request_bandit as base
from mirrorframe.io import read_jsonl

EPOCHS = (1,4,16,48)
METHODS = ("RL","CE")
PREVIOUS = official.RUNS/"request_official_20261205T013243Z_pengxingchen-91"
DEVOLD = official.TRAIN
load,save,check,sha = base.load,base.immutable,base.check,base.sha


def start(x, groups, bank, cfg):
    prior=x[:,-4]>x[:,-3]
    near=local.neighbors(x,bank['bank'],groups,bank['groups'])
    delta=bank['gains'][near[:,:cfg['k']]].mean(axis=1)
    return np.where(prior,1.,-1.)+delta/cfg['beta']


def model(dim):
    net=nn.Sequential(nn.Linear(dim,48),nn.Tanh(),nn.Linear(48,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def train(out,seed,arm,x,z0,gains,dx,dz):
    torch.manual_seed(seed)
    net=model(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    rng=np.random.default_rng(seed)
    x,z0,gains,dx,dz=[torch.tensor(v,dtype=torch.float32) for v in (x,z0,gains,dx,dz)]
    preds={}
    trajectory=[]
    for epoch in range(1,max(EPOCHS)+1):
        order=rng.permutation(len(x)); losses=[]
        for idx in np.array_split(order, int(np.ceil(len(x)/64))):
            z=z0[idx]+net(x[idx]).flatten()
            p=z.sigmoid()
            kl=p*(z-z0[idx])-F.softplus(z)+F.softplus(z0[idx])
            g=gains[idx]
            loss=-p*g if arm=="RL" else (g!=0)*(F.softplus(z)-(g>0).float()*z)
            loss=(loss+.02*kl).mean()
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            losses.append(loss.item())
        trajectory.append(dict(epoch=epoch,updates=len(losses),loss=float(np.mean(losses))))
        if epoch in EPOCHS:
            path=out/f"{seed}_{arm}_{epoch}.pt"
            torch.save(net.state_dict(),path)
            restored=model(x.shape[1]);restored.load_state_dict(torch.load(path,weights_only=True))
            with torch.no_grad():
                a=net(dx).flatten();b=restored(dx).flatten()
                check(torch.equal(a,b) and torch.isfinite(b).all(),"Reload")
                preds[str(epoch)]=(dz+b>0).tolist()
    save(out/f"trace_{seed}_{arm}.json",trajectory)
    return preds


def packet(seed,hashes):
    path=official.TRAIN/f"policy_{seed}.json"
    ck=load(path);bank=official.TRAIN/f"bank_{seed}.npz"
    check(sha(path)==hashes[path] and sha(bank)==ck["bank"]==hashes[bank],"Changed starting policy")
    return ck,np.load(bank)


def decide(out):
    torch.set_num_threads(1)
    hashes=official.frozen_assets()
    dev=base.joint.public_rows(base.joint.OLD,"dev")
    train_items=base.joint.public_rows(base.joint.OLD,"train")
    groups=[i["source_group"] for i in dev]
    counts={};training={}
    for s in base.SEEDS:
        print(s,"training",flush=True)
        ck,bank=packet(s,hashes)
        x,g=bank["bank"],bank["gains"]
        check(list(bank["groups"])==[i["source_group"] for i in train_items] and not set(groups)&set(bank["groups"]),"Split")
        ds=base.data("dev",s,dev)
        dx=local.encode(dev,ds,ck["vocab"])
        cfg=ck["arms"]["RL"]["best"]
        z=start(x,bank["groups"],bank,cfg);dz=start(dx,groups,bank,cfg)
        old=load(DEVOLD/f"blind_{s}.json")
        check(sha(DEVOLD/f"blind_{s}.json")==hashes[DEVOLD/f"blind_{s}.json"] and
              all(r["id"]==i["id"] and r["RL"]["request"]==bool(v>0) and r["direct"]==d[2] and r["forced"]==d[3]
                  for r,i,v,d in zip(old,dev,dz,ds,strict=True)),"Dev initialization")
        training[s]=dict(n=len(x),sources=len(set(bank["groups"])),positive=int(sum(g>0)),negative=int(sum(g<0)),tie=int(sum(g==0)))
        actions={a:train(out,s,a,x,z,g,dx,dz) for a in METHODS}
        save(out/f"dev_actions_{s}.json",actions)
        bank.close()
    y=base.targets("dev",dev)
    for s in base.SEEDS:
        old=load(DEVOLD/f"blind_{s}.json")
        actions=load(out/f"dev_actions_{s}.json")
        direct=np.array([r["direct"] for r in old]);asked=np.array([r["forced"] for r in old])
        scores={a:{e:int(sum(np.where(v,asked,direct)==y)) for e,v in actions[a].items()} for a in METHODS}
        scores["Agent"]=sum(int(r["parent"]==t) for r,t in zip(old,y))
        scores["local"]=sum(int(r["RL"]["answer"]==t) for r,t in zip(old,y))
        counts[s]=scores
    chosen={a:max(EPOCHS,key=lambda e:(sum(c[a][str(e)] for c in counts.values()),-e)) for a in METHODS}
    save(out/"selection.json",dict(epochs=chosen,counts=counts,training=training,
        weights={str(s):{a:sha(out/f"{s}_{a}_{chosen[a]}.pt") for a in METHODS} for s in base.SEEDS}))


def test(out):
    selection=load(out/"selection.json")
    hashes=official.frozen_assets()
    items=load(official.TEST/"items.json")
    check(sha(official.TEST/"items.json")==hashes[official.TEST/"items.json"] and len(items)==1107,"Test identity")
    groups=[i["source_group"] for i in items]
    for s in base.SEEDS:
        print(s,"official",flush=True)
        ck,bank=packet(s,hashes)
        path=PREVIOUS/f"pred_{s}.json"
        check(sha(path)==load(PREVIOUS/"seal.json")[str(s)],"Previous prediction identity")
        old=load(path); adapter=load(official.TEST/f"pred_{s}.json")["adapter_sha256"]
        def read_view(i,kind):
            f=official.TEST/str(s)/kind/(i["id"]+".json")
            rec=load(f);name="items.json" if kind=="marked" else "inputs.json"
            check((rec["id"],rec["weight"],rec["source"])==(i["id"],adapter,hashes[official.TEST/name]),"View identity")
            return base.rotations(rec["scores"])
        states=[]
        for i,r in zip(items,old,strict=True):
            check(i["id"]==r["id"],"Question ID")
            p=r["actions"]["Agent"]; view=read_view(i,"raw")
            states.append((base.features(view,p,i),p))
        x=local.encode(items,states,ck["vocab"])
        z=start(x,groups,bank,ck["arms"]["RL"]["best"])
        check(np.array_equal(z>0,[r["actions"]["RL"] for r in old]),"Official starting actions")
        bank.close()
        acts={}
        for a in METHODS:
            e=selection["epochs"][a];f=out/f"{s}_{a}_{e}.pt"
            check(sha(f)==selection["weights"][str(s)][a],"Weights")
            net=model(x.shape[1]);net.load_state_dict(torch.load(f,weights_only=True))
            with torch.no_grad():
                v=net(torch.tensor(x,dtype=torch.float32)).flatten().numpy()
            acts[a]=(z.astype(np.float32)+v)>0
        rows=[]
        for j,(i,r) in enumerate(zip(items,old,strict=True)):
            ask={a:bool(v[j]) for a,v in acts.items()};ask["Agent"]=r["actions"]["Agent"]
            tool=r["tool_answer"]
            if any(ask.values()) and tool is None:
                check(not r["actions"]["Agent"],"Missing parent")
                official.observation(i)
                tool=(base.public_raw_choice(read_view(i,"marked"),[base.text_body(o) for o in i["options"]])
                      if i["observation"] else r["direct"])
            answers={a:int(tool if flag else r["direct"]) for a,flag in ask.items()}
            check(answers["Agent"]==r["answers"]["Agent"],"Agent changed")
            rows.append(dict(id=i["id"],actions=ask,answers=answers,local=r["answers"]["RL"],category=i["category"]))
        save(out/f"pred_{s}.json",rows)
    save(out/"seal.json",{s:sha(out/f"pred_{s}.json") for s in base.SEEDS})
    official.grade(out,items,hashes)
    refs={r["id"]:"ABCD".index(r["answer"]) for r in read_jsonl(official.GOLD)}
    diffs=[]
    for s in base.SEEDS:
        rows=load(out/f"pred_{s}.json")
        diffs.append(np.array([int(r["answers"]["RL"]==refs[r["id"]])-int(r["local"]==refs[r["id"]]) for r in rows]))
    save(out/"vs_local.json",dict(net=[int(d.sum()) for d in diffs],paired=base._bootstrap(items,{"RL-local":np.mean(diffs,axis=0)})))


if __name__=="__main__":
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(code=sha(__file__),source="b9139479",epochs=EPOCHS,arms=METHODS,kl=.02,
         optimizer="AdamW lr .003 wd .01 clip 1, 36 batches/epoch",selection="highest summed development correct, then earliest epoch per arm; one official evaluation",
         start="frozen local RL logit + zero-initialized residual, both arms; train excludes same-source neighbors"))
    decide(out);test(out)
