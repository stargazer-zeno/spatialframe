"""Train original-question LoRA from the pinned native_final_review_v2 release.

Usage: train_native_sft_v1.py OUTPUT [--smoke]. Read original images, questions,
options and official train answers. Write a protocol, step metrics and adapter.
"""
import argparse
import io
import json
import hashlib
import math
import os
from pathlib import Path
import random
import subprocess
import time

from mirrorframe.io import read_jsonl, sha256, write_json
from mirrorframe.overlay_diagnostic import free_gpus

DATA = Path('data/annotations/native_final_review_v2')
MODEL = Path('/root/nas/model/Qwen3.5-4B')
SEED = 20260920
HASHES = {
    'train_inputs.jsonl': '7cf41c7cbb06596abc2deb842767b2850fdf0baf03bcf35f49cd72328717b72e',
    'train_gold.jsonl': '3a9f93420974e7c2b2ffdab28570dc63b31485d922ba01a3a02e1b16f6291285',
    'sources.jsonl': 'af893ee8cb81794f1e4ef1e67bf4c0d3419f40f2828dff556e061494fd0c023d',
}


def frozen_rows():
    for name, digest in HASHES.items():
        if sha256(DATA / name) != digest:
            raise ValueError(f'Changed release file: {name}')
    inputs, gold, sources = [read_jsonl(DATA / name) for name in HASHES]
    ids = [row['id'] for row in inputs]
    if len(set(ids)) != 2247 or len(ids) != 2247:
        raise ValueError('Invalid train IDs')
    for side in (gold, sources):
        if [row['id'] for row in side] != ids:
            raise ValueError('Unaligned release')
    rows = list(zip(inputs, gold, sources))
    for row, label, _ in rows:
        n = len(row['options'])
        if n not in (2, 4) or label['n'] != n or label['answer'] not in list('ABCD'[:n]):
            raise ValueError(row['id'])
    random.Random(SEED).shuffle(rows)
    return rows


def train(out, smoke):
    rows = frozen_rows()
    if smoke:
        rows = rows[:8]
    free, raw = free_gpus()
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid',
                                    '--format=csv,noheader'], text=True).splitlines()
    uuid = next((uid for _, uid in free if uid not in busy), None)
    if uuid is None:
        raise RuntimeError('No idle GPU')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    set_seed(SEED)
    steps = math.ceil(len(rows) / 8)
    write_json(out / 'protocol.json', dict(dataset=HASHES, seed=SEED, model=str(MODEL),
               model_config_sha256=sha256(MODEL / 'config.json'), gpu=uuid, before_load=raw,
               runner_sha256=sha256(Path(__file__)), smoke=smoke, epochs=1, steps=steps,
               samples=len(rows), accumulation=8, learning_rate=1e-4, warmup=8,
               max_pixels=262144, rank=8, alpha=16, weight_decay=0.01, dropout=0,
               order_sha256=hashlib.sha256('\n'.join(r['id'] for r, _, _ in rows).encode()).hexdigest()))
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    processor.image_processor.max_pixels = 262144
    processor.image_processor.size['longest_edge'] = 262144
    model = AutoModelForImageTextToText.from_pretrained(MODEL, local_files_only=True,
                dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
    projections = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv'}
    targets = [n for n, m in model.named_modules() if 'language_model' in n and
               n.split('.')[-1] in projections and isinstance(m, torch.nn.Linear)]
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                           target_modules=targets, task_type='CAUSAL_LM'))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.requires_grad and ('language_model' not in n or 'lora_' not in n)
           for n, p in model.named_parameters()):
        raise ValueError('Unexpected trainable parameters')
    probe = next(p for n, p in model.named_parameters() if 'lora_B' in n)
    initial = probe.detach().clone()
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    start = time.monotonic()
    with (out / 'steps.jsonl').open('x') as log:
        for offset in range(0, len(rows), 8):
            group = rows[offset:offset + 8]
            losses = []
            for row, label, source in group:
                raw_image = Path(row['image']).read_bytes()
                if hashlib.sha256(raw_image).hexdigest() != source['image_sha256']:
                    raise ValueError(f"Image mismatch {row['id']}")
                with Image.open(io.BytesIO(raw_image)) as im:
                    image = im.convert('RGB')
                prompt = '\n'.join([row['question'], *row['options'], 'Answer with the option letter only.'])
                user = dict(role='user', content=[dict(type='image', image=image), dict(type='text', text=prompt)])
                batch = processor.apply_chat_template([user], tokenize=True, add_generation_prompt=True,
                            enable_thinking=False, return_dict=True, return_tensors='pt').to(model.device)
                suffix = processor.tokenizer.encode(label['answer'] + '<|im_end|>', add_special_tokens=False)
                tail = batch.input_ids.new_tensor([suffix])
                labels = torch.cat([torch.full_like(batch.input_ids, -100), tail], dim=1)
                batch['input_ids'] = torch.cat([batch.input_ids, tail], dim=1)
                batch['attention_mask'] = torch.cat([batch.attention_mask, torch.ones_like(tail)], dim=1)
                if 'mm_token_type_ids' in batch:
                    batch['mm_token_type_ids'] = torch.cat([batch.mm_token_type_ids, torch.zeros_like(tail)], dim=1)
                loss = model(**batch, labels=labels).loss
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                (loss / len(group)).backward()
                losses.append(loss.item())
            step = offset // 8 + 1
            lr = 1e-4 * min(step / 8, (steps - step + 1) / max(1, steps - 8))
            opt.param_groups[0]['lr'] = lr
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            delta = (probe.detach() - initial).abs().max().item()
            if step == 1 and not delta > 0:
                raise ValueError('LoRA did not update')
            rec = dict(step=step, samples=offset+len(group), loss=sum(losses)/len(group),
                       lr=lr, grad_norm=float(norm), parameter_delta=delta, seconds=time.monotonic()-start)
            print(json.dumps(rec), file=log, flush=True)
    model.save_pretrained(out / 'adapter')
    write_json(out / 'result.json', dict(steps=steps, samples=len(rows), smoke=smoke,
               weights_sha256=sha256(out / 'adapter/adapter_model.safetensors')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    train(args.output, args.smoke)
