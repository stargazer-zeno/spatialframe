"""Single-card, text-only MQ73 controller capture. No task answers or images.

python -B scripts/mq73_capture.py MQ8 MODELS BLIND DEST
Expose one authorized card by UUID. Reads only historical model configuration,
pinned local weights and the question-only export. Produces private action logits.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import time

import numpy as np

from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq73_blind import read_questions, SEED, LETTERS, PROMPT

REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CAP = 11776
RESERVE = 15360
MIB = 2**20
BATCH = 4


def guard(torch, required=RESERVE):
    free = int(torch.cuda.mem_get_info()[0]//MIB)
    require(free >= required, "free memory safety floor")
    return free


def template(tokenizer, text):
    return tokenizer.apply_chat_template([dict(role="user", content=PROMPT+text)],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def run(archive, models, blind, dest):
    import torch
    import transformers
    start = time.monotonic()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(uuid.startswith("GPU-") and "," not in uuid and torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported(), "single BF16 card required")
    clean = lambda s: str(s).lower().removeprefix("gpu-").replace("-", "")
    require(clean(torch.cuda.get_device_properties(0).uuid) == clean(uuid), "GPU binding")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    mem = guard(torch, CAP+RESERVE)
    torch.cuda.set_per_process_memory_fraction(CAP*MIB/torch.cuda.mem_get_info()[1], 0)
    cfg = load(archive/"q4/config.json")
    require(cfg["revision"] == REV and cfg["model"] == "Qwen3.5-4B" and
            (sys.version, torch.__version__, transformers.__version__, torch.version.cuda) ==
            tuple(cfg[k] for k in ("python", "torch", "transformers", "cuda")), "config mismatch")
    root = models/cfg["model"]
    verify(root, cfg["metadata"])
    inputs = read_questions(blind)
    pro = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True)
    pro.padding_side = "left"
    ids = [pro.encode(k, add_special_tokens=False) for k in LETTERS]
    require(ids == [[j] for j in range(32, 47)], "alphabet")
    dest.mkdir()
    rec = dict(revision=REV, device=uuid, pid=os.getpid(), host=os.uname().nodename,
               model=cfg["model"], free_mib=mem, reserve_mib=RESERVE, cap_mib=CAP,
               seed=SEED, size=BATCH, bf16=True, attention="sdpa", thinking=False,
               ids=ids, prompt=sha256(PROMPT.encode()).hexdigest(),
               code=digest(Path(__file__)), blind=digest(blind/"seal.json"),
               runtime={k: cfg[k] for k in ("python", "torch", "transformers", "cuda")})
    dump(dest/"config.json", rec)
    model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        root, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda:0"}).eval()
    projection = model.get_output_embeddings().weight[np.arange(32, 47)].float().detach()
    print("ready", os.getpid(), guard(torch), flush=True)

    def forward(texts):
        prompts = [template(pro, t) for t in texts]
        batch = pro(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        length = batch.attention_mask.sum(1).tolist()
        require(min(length) > 0 and max(length) < 512 and batch.attention_mask[:, -1].all(), "padding")
        x = {k: batch[k].to("cuda") for k in ("input_ids", "attention_mask")}
        guard(torch)
        torch.cuda.synchronize()
        tick = time.monotonic()
        hidden = model.model(**x, use_cache=False).last_hidden_state[:, -1].float()
        logits = (hidden @ projection.T).cpu().numpy()
        elapsed = time.monotonic()-tick
        require(logits.shape == (len(texts), len(ids)) and np.isfinite(logits).all(), "output")
        free = guard(torch)
        time.sleep(max(.15, 9*elapsed))
        return dict(logits=logits.tolist(), tokens=length, seconds=elapsed, free_mib=free,
                    padded=int(batch.input_ids.numel()))

    with torch.inference_mode():
        pilot = forward(["Which side?", "Select an observation."])
        dump(dest/"pilot.json", pilot)
        print("synthetic pilot OK", pilot["tokens"], flush=True)
        n, tokens, padded, active, floor = 0, 0, 0, 0., mem
        with (dest/"raw.jsonl").open("x") as f:
            import json
            for i in range(0, len(inputs), BATCH):
                row = forward(inputs[i:i+BATCH])
                f.write(json.dumps(dict(i=i, **row), allow_nan=False)+"\n")
                f.flush()
                n += len(row["tokens"])
                tokens += sum(row["tokens"])
                padded += row["padded"]
                active += row["seconds"]
                floor = min(floor, row["free_mib"])
                if i % 80 == 0 or n == len(inputs):
                    print(n, "questions", tokens, "tokens", floor, "minimum free MiB", flush=True)
    stats = dict(n=n, batches=(n+BATCH-1)//BATCH, tokens=tokens, padded=padded,
                 forward_seconds=active, wall_seconds=time.monotonic()-start, minimum_free_mib=floor,
                 peak_allocated_mib=int(torch.cuda.max_memory_allocated()//MIB),
                 peak_reserved_mib=int(torch.cuda.max_memory_reserved()//MIB))
    print(stats, flush=True)
    dump(dest/"usage.json", stats)
    dump(dest/"seal.json", dict(files={p.name: digest(p) for p in dest.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "models", "blind", "dest"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
