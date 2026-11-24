"""Train a balanced shared visual agent, then paired interactive RL and supervised controls.

Run with RUN and a stage. Checkpoints bind data, trainer and parent weights; per-step
records preserve sampled paths, terminal rewards, optimizer state and actual exposures.
"""
import argparse
import math
import os
import random
import shutil
import time
from pathlib import Path

from unified_native_sft import INIT, SEED, atom, forward, model_and_processor, read, read_jsonl, released, route_prompt, sha256, write_jsonl

PREVIOUS = Path("artifacts/runs/unified_sft_20261124T022451Z_pengxingchen-91")
RELEASE = Path("reports/unified_agent_trajectories_v1/full")
FIRST_SEED = 20261124
SUPERVISION = Path("data/annotations/native_final_review_v2")


def prepared(run):
    cfg = read(run / "protocol.json")
    for name, digest in cfg["files"].items():
        if sha256(name) != digest:
            raise ValueError(f"Changed frozen input {name}")
    return cfg


def prepare(run):
    run.mkdir(parents=True, exist_ok=False)
    prev = read(PREVIOUS / "protocol.json")
    for name in ("train", "dev"):
        assert sha256(PREVIOUS / (name + ".jsonl")) == prev[name]
    assert sha256(INIT / "adapter_model.safetensors") == prev["init"]
    demos = released("demos")
    inputs = {r["id"]: r for r in released("inputs")}
    ledger = {r["id"]: r for r in released("ledger")}
    hard = released("hard")
    by_id = {r["id"]: r for r in demos}
    gold = {r["id"]: r["answer"] for r in read_jsonl(SUPERVISION / "train_gold.jsonl")}
    assert len(gold) == len(inputs) == 2247 and len(hard) == 725
    assert len(demos) == 1842 and sum(r["action"] == "tool" for r in demos) == 108
    source = Path(read(RELEASE / "audit.json")["run"])
    queue = {r["id"]: r for r in read_jsonl(source / "queue.jsonl")}
    rows = []
    for label in hard:
        key = label["id"]
        x = inputs[key]
        assert gold[key] == label["answer"] and sha256(x["image"]) == queue[key]["image_sha256"]
        if x["observation"]:
            obs = read(source / "results" / (key + ".json"))["observation"]
            assert obs["status"] == "ok" and sha256(x["observation"]) == obs["proposed_image_sha256"]
        demo = by_id.get(key)
        action = None if demo is None or demo.get("mask_action") else int(demo["action"] == "tool")
        assert (ledger[key]["status"] == "ok") == bool(x["observation"])
        rows.append(dict(input=x, answer=label["answer"], action=action))
    assert len(set(r["input"]["id"] for r in rows)) == 725
    write_jsonl(run / "hard.jsonl", rows)
    paths = [Path(__file__).resolve(), PREVIOUS / "train.jsonl", PREVIOUS / "dev.jsonl", run / "hard.jsonl",
             INIT / "adapter_model.safetensors", RELEASE / "audit.json", SUPERVISION / "train_gold.jsonl",
             Path("scripts/unified_native_sft.py"), Path("scripts/native_answer_rl.py"),
             Path("scripts/eval_native_tool_val.py")]
    atom(run / "protocol.json", dict(files={str(p.resolve()): sha256(p) for p in paths},
         model=prev["model"], base_url=prev["base_url"], balanced_seed=SEED, paired_seed=FIRST_SEED,
         replication_seeds=[20261125, 20261126], balanced_weights=[594/972,594/216],
         balanced_lr=1e-5, paired_lr=3e-6, warmup=8, beta=.02, temperature=.8,
         draws=8, paired_batch=4, balanced_batch=8, balanced_examples=1842, hard_examples=725,
         epochs=1, parent=str(INIT.resolve()), source=str(source),
         matched="same sampled route exposures as RL, CE to gold on those images; trusted action CE once when present",
         replication="two more paired seeds iff first dev RL has positive tool net corrections and beats balanced and CE by original correct count",
         endpoint="all completed paired seeds; first seed also reported separately; no selection, no refit; historical official test, original and per-order routing for circular scoring"))


def view(x, tool):
    if tool and x["observation"]:
        return dict(x, image=x["observation"])
    return dict(x, crop=None)


def start_model(path, seed, train=False):
    from transformers import set_seed
    from mirrorframe.overlay_diagnostic import free_gpus
    import subprocess
    free, _ = free_gpus()
    busy = set(subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],text=True).splitlines())
    available = [u for _, u in free if u not in busy]
    if not available:
        raise RuntimeError("No idle GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = available[0]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    set_seed(seed)
    model, proc = model_and_processor(path, train)
    return model, proc


def balanced_example(model, proc, pair, cfg):
    x, d = pair["input"], pair["target"]
    tool = int(d["action"] == "tool")
    route_loss = None
    if not d.get("mask_action", False):
        route_loss = -forward(model, proc, route_prompt(x)).log_softmax(0)[tool]
    answer_loss = -forward(model, proc, view(x, tool)).log_softmax(0)["ABCD".index(d["answer"])]
    loss = answer_loss if route_loss is None else (answer_loss + cfg["balanced_weights"][tool]*route_loss)/2
    return loss, dict(id=d["id"], action=tool, mask=d.get("mask_action",False), answer=d["answer"])


def checked_parent(run):
    parent = run / "balanced"
    assert read(parent / "result.json")["sha"] == sha256(parent / "adapter/adapter_model.safetensors")
    return parent / "adapter"


def references(run):
    import torch
    cfg = prepared(run)
    model, proc = start_model(checked_parent(run), FIRST_SEED)
    rows = read_jsonl(run / "hard.jsonl")
    saved = []
    with torch.inference_mode():
        for pair in rows:
            x = pair["input"]
            logits = [forward(model, proc, route_prompt(x)).tolist(), forward(model, proc, view(x, False)).tolist()]
            logits.append(forward(model, proc, view(x, True)).tolist() if x["observation"] else logits[1])
            saved.append(dict(id=x["id"], logits=logits))
    atom(run / "references.json", dict(parent=sha256(checked_parent(run)/"adapter_model.safetensors"),
         protocol=sha256(run/"protocol.json"), rows=saved))


def paired_example(model, proc, pair, cfg, ref, rng, matched):
    import torch
    from mirrorframe.pipeline_training import advantages
    x = pair["input"]
    y = "ABCD".index(pair["answer"])
    temp, draws = cfg["temperature"], cfg["draws"]
    route = (forward(model, proc, route_prompt(x))/temp).log_softmax(0)
    def sample(lp, count):
        return torch.multinomial(lp.detach().exp().cpu(), count, True, generator=rng).tolist()
    moves = sample(route, draws) if matched is None else matched["moves"]
    logps, picks = {}, [None]*draws
    for used in sorted({bool(m and x["observation"]) for m in moves}):
        logps[used] = (forward(model, proc, view(x, used))/temp).log_softmax(0)
        indices = [i for i,m in enumerate(moves) if bool(m and x["observation"]) == used]
        if matched is None:
            for i, a in zip(indices, sample(logps[used], len(indices))):
                picks[i] = a
    def ref_kl(lp, ref_idx):
        frozen = torch.tensor(ref[ref_idx], device=lp.device).div(temp).log_softmax(0)
        return (frozen.exp()*(frozen-lp)).sum()
    kl = ref_kl(route, 0)
    for used, lp in logps.items():
        fraction = sum(bool(m and x["observation"]) == used for m in moves)/draws
        kl = kl + fraction*ref_kl(lp, 1+int(used))
    record = dict(id=x["id"], target=y, moves=moves, available=bool(x["observation"]),
                  route_logp=route.detach().tolist(), answer_logp={str(int(k)):v.detach().tolist() for k,v in logps.items()},
                  kl=float(kl.detach()))
    if matched is None:
        rewards = [int(a == y) for a in picks]
        adv, std = advantages(rewards)
        joint = torch.stack([route[m] + logps[bool(m and x["observation"])][a] for m,a in zip(moves,picks)])
        ratio = (joint-joint.detach()).exp()
        advantage = torch.tensor(adv, device=route.device)
        task = -torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage).mean()
        record.update(picks=picks,rewards=rewards,advantages=adv,std=std)
    else:
        task = -torch.stack([logps[bool(m and x["observation"])][y] for m in moves]).mean()
        if pair["action"] is not None:
            task = task - route[pair["action"]]
        record.update(supervised_action=pair["action"])
    return task + cfg["beta"]*kl, record


def train(run, arm, seed, smoke=False):
    import torch
    cfg = prepared(run)
    balanced = arm == "balanced"
    name = arm if balanced else f"{arm}_{seed}"
    out = run / (("smoke_" if smoke else "") + name)
    out.mkdir(exist_ok=True)
    ck = out / "resume.pt"
    init = INIT if balanced else checked_parent(run)
    init_sha = sha256(init / "adapter_model.safetensors")
    model, proc = start_model(init, SEED if balanced else seed, True)
    rows = read_jsonl(PREVIOUS / "train.jsonl" if balanced else run / "hard.jsonl")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    if not balanced:
        rows.sort(key=lambda r:r["input"]["id"])
        random.Random(seed).shuffle(rows)
        refs = read(run/"references.json")
        assert refs["parent"] == init_sha and refs["protocol"] == sha256(run/"protocol.json")
        by_id = {r["id"]:r["logits"] for r in refs["rows"]}
    batch_size = cfg["balanced_batch"] if balanced else cfg["paired_batch"]
    if smoke:
        if balanced:
            rows=[next(r for r in rows if r["target"]["action"]=="tool"), next(r for r in rows if r["target"].get("mask_action")),next(r for r in rows if r["target"].get("mask_action") is False)]*2
            batch_size=3
        else:
            rows=rows[:2*batch_size]
    steps = math.ceil(len(rows)/batch_size)
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    assert params and all("language_model" in k and "lora_" in k for k in params)
    probe = next(p for k,p in params.items() if "lora_B" in k)
    initial = probe.detach().clone()
    lr = cfg["balanced_lr" if balanced else "paired_lr"]
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=.01)
    frozen = dict(protocol=sha256(run/"protocol.json"),parent=init_sha,arm=arm,seed=seed,smoke=smoke)
    if not balanced: frozen["refs"]=sha256(run/"references.json")
    step0 = 0
    if ck.exists():
        saved = torch.load(ck, map_location="cpu",weights_only=False)
        assert saved["frozen"] == frozen
        with torch.no_grad():
            for k,p in params.items(): p.copy_(saved["weights"][k])
        opt.load_state_dict(saved["opt"])
        rng.set_state(saved["rng"])
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"])
        step0 = saved["step"]
    clock = time.monotonic()
    for step in range(step0+1,steps+1):
        selected = rows[(step-1)*batch_size:step*batch_size]
        mate = None
        if arm == "ce":
            other = run / (("smoke_" if smoke else "")+f"rl_{seed}") / "steps" / f"{step:04}.json"
            mate = read(other)["rows"]
            assert [e["id"] for e in mate] == [r["input"]["id"] for r in selected]
        warm = min(cfg["warmup"], steps)
        actual_lr = lr*min(step/warm,(steps-step+1)/max(1,steps-warm+1))
        opt.param_groups[0]["lr"] = actual_lr
        opt.zero_grad(set_to_none=True)
        trace=[]
        for i,pair in enumerate(selected):
            if balanced:
                loss,rec=balanced_example(model,proc,pair,cfg)
            else:
                loss,rec=paired_example(model,proc,pair,cfg,by_id[pair["input"]["id"]],rng,None if mate is None else mate[i])
            (loss/len(selected)).backward()
            trace.append(dict(rec, loss=float(loss.detach())))
        norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True))
        opt.step()
        atom(out/"steps"/f"{step:04}.json", dict(step=step,lr=actual_lr,norm=norm,rows=trace))
        if step%32==0 or step==steps or smoke:
            tmp=ck.with_suffix(".tmp")
            torch.save(dict(frozen=frozen,step=step,weights={k:p.detach().cpu() for k,p in params.items()},
                opt=opt.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),rng=rng.get_state()),tmp)
            os.replace(tmp,ck)
    change=float((probe-initial).abs().max().detach())
    assert change>0
    model.save_pretrained(out/"adapter")
    model.eval()
    with torch.inference_mode():
        probe_scores=forward(model,proc,view(rows[0]["input"],False)).tolist()
    atom(out/"result.json",dict(**frozen,steps=steps,examples=len(rows),change=change,sha=sha256(out/"adapter/adapter_model.safetensors"),
         peak_bytes=torch.cuda.max_memory_allocated(),session_seconds=time.monotonic()-clock,
         probe_id=rows[0]["input"]["id"],probe=probe_scores))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", choices=["prepare","balanced","references","rl","ce"])
    parser.add_argument("--seed",type=int,default=FIRST_SEED)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    run=args.run.resolve()
    if args.stage=="prepare":prepare(run)
    elif args.stage=="references":references(run)
    else:train(run,args.stage,args.seed,args.smoke)
