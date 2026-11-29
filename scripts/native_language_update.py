"""Verify a paired language-LoRA update on the frozen Agent. Invoke with a new NAS run path.

Only original training questions enter this functional check. Compute the change in
answer logits on a fixed view and add it to the frozen Agent logits. Replay saved
weights on the same inputs before reporting either arm as complete.
"""
from pathlib import Path
import sys
import numpy as np
import native_shared_residual as shared
from native_chain_scores import load_new_model, validated_pixels
from native_answer_rl import forward

d,t=shared.d,shared.t


def run(out):
    import torch
    out.mkdir(parents=True,exist_ok=False)
    seed=shared.SEEDS[0]
    weights=d.load(t.j.OLD/"protocol.json")["weights"]
    adapter=next(a for a in weights["adapters"] if a["seed"]==seed)
    path=Path(adapter["adapter"]);d.check(d.sha(path)==adapter["sha256"] and d.sha(path.parent/"adapter_config.json")==adapter["adapter_config_sha256"],"Adapter hash")
    base=Path(d.load(t.J/"resources.json")["run"])
    source=base/str(seed)/"train_features.json"
    d.check(d.sha(source)==d.load(source.parent/"chain_freeze.json")["train_features"],"Feature hash")
    items=t.j.public_rows(t.j.OLD,"train");rows=d.load(source);gold=shared.targets(items,"train")
    d.check([i["id"] for i in items]==[r["id"] for r in rows],"Row alignment")
    # Cover all operational input types. Selection uses public attributes, never correctness.
    ix=[next(i for i,(r,item) in enumerate(zip(rows,items)) if bool(r["available"])==marked and len(item["options"])==n) for n in (2,4) for marked in (False,True)]
    views=[]
    for i in ix:
        item=items[i];validated_pixels(item);marked=rows[i]["available"]
        views.append(dict(image=item["observation"] if marked else item["image"],crop=item["crop"] if marked else None,question=item["question"],options=item["options"]))
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),source=d.sha(source),adapter=adapter["sha256"],ids=[items[i]["id"] for i in ix],views=["marked" if rows[i]["available"] else "raw" for i in ix],lr=1e-5,step=1,seed=seed,usage="training-only functional check"))
    model,proc,gpu=load_new_model(weights["base"],path.parent)
    paired_ref=None
    for arm in ("RL","CE"):
        name=arm.lower()+"_update"
        model.load_adapter(str(path.parent),adapter_name=name,is_trainable=True)
        model.set_adapter(name);model.eval()
        params={k:p for k,p in model.named_parameters() if p.requires_grad}
        d.check(len(params)>0 and all("lora_" in k and "."+name+"." in k and "visual" not in k for k in params),"Unexpected trainable weights")
        frozen=dict(model.named_parameters())
        # Copy the live, frozen SFT representation so adapter-load casting cannot change the start.
        with torch.no_grad():
            for k,p in params.items():
                src=frozen[k.replace("."+name+".",".default.")]
                p.data=p.data.to(dtype=torch.float32)
                p.copy_(src)
        d.check(all(torch.equal(p.detach(),frozen[k.replace("."+name+".",".default.")].detach()) for k,p in params.items()),"Weight initialization differs")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        optimizer=torch.optim.AdamW(params.values(),lr=1e-5,weight_decay=0.)
        optimizer.zero_grad(set_to_none=True)
        first=next(iter(params.values()));before=first.detach().clone()
        ref=[forward(model,proc,v).detach() for v in views]
        if paired_ref is None:paired_ref=[z.cpu().clone() for z in ref]
        else:d.check(all(torch.equal(z.cpu(),q) for z,q in zip(ref,paired_ref,strict=True)),"Paired reference differs")
        base_logits=[];losses=[]
        for i,v,z0 in zip(ix,views,ref,strict=True):
            z=forward(model,proc,v)
            d.check(torch.equal(z.detach(),z0),"Initialization logits differ")
            parent=z.new_tensor(rows[i]["base_logits"])
            joint=parent+(z-z0)
            d.check(t.j.old.evidence.choose(joint.detach().tolist(),v["options"])==rows[i]["agent"],"Wrong initial answer")
            lp=joint.log_softmax(0)[int(gold[i])]
            loss=-lp.exp() if arm=="RL" else -lp
            (loss/len(ix)).backward();losses.append(float(loss.detach()));base_logits.append(parent.tolist())
        norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True));optimizer.step()
        delta=float((first.detach()-before).abs().max())
        d.check(norm>0 and delta>0,"No update")
        with torch.no_grad():post=[forward(model,proc,v).tolist() for v in views]
        d.check(any(z!=z0.tolist() for z,z0 in zip(post,ref)),"No observable score change")
        dest=out/arm;model.save_pretrained(dest,selected_adapters=[name])
        restored=name+"_reloaded"
        model.load_adapter(str(dest/name),adapter_name=restored,is_trainable=False)
        model.set_adapter(restored);model.eval()
        from safetensors.torch import load_file
        disk=load_file(str(dest/name/"adapter_model.safetensors"))
        restored_params={k:v for k,v in model.named_parameters() if "."+restored+"." in k}
        d.check(len(disk)==len(restored_params)==len(params),"Checkpoint coverage")
        with torch.no_grad():
            for k,param in restored_params.items():
                key=k.replace("."+restored+".",".")
                param.data=disk[key].to(device=param.device,dtype=torch.float32)
                d.check(torch.equal(param,params[k.replace("."+restored+".","."+name+".")]),"Saved tensor mismatch")
        with torch.no_grad():again=[forward(model,proc,v).tolist() for v in views]
        d.check(again==post,"Saved adapter fails exact replay")
        d.immutable(dest/"verification.json",dict(seed=seed,gpu=gpu,n=len(ix),trainable_tensors=len(params),gradient_norm=norm,probe_delta=delta,losses=losses,base_logits=base_logits,ref=[r.tolist() for r in ref],post=post,weight=d.sha(dest/name/"adapter_model.safetensors"),reloaded=True))
        model.set_adapter("default")
    d.immutable(out/"complete.json",{a:d.sha(out/a/"verification.json") for a in ("RL","CE")})


if __name__=="__main__":
    run(Path(sys.argv[1]))
