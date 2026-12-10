"""Train or verify the 9B scale adapter. Usage: RUN smoke|reload|SEED.

Reuses the pinned 4B data order and training loop with the 9B base. Writes
adapter, exact order, step/memory receipts, and eight-example reload logits.
"""
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image
from train_native_sft_v1 import frozen_rows
import train_native_sft_v1 as frozen
from mirrorframe.overlay_diagnostic import free_gpus
from mirrorframe.io import sha256,write_json as save

MODEL=Path('/root/nas/model/Qwen3.5-9B')


def idle(gpu_index=None):
    """Select an idle permitted 3090, optionally restricted to a specific board."""
    allowed=('1','2') if gpu_index is None else (str(gpu_index),)
    if any(index not in ('1','2') for index in allowed):
        raise ValueError('Only GPU 1 or 2 can be used')
    deadline=time.monotonic()+60
    while True:
        available,raw=free_gpus()
        busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
        selected=next((u for i,u in available if i in allowed and u not in busy),None)
        if selected:
            os.environ['CUDA_VISIBLE_DEVICES']=selected
            return selected,raw
        if time.monotonic()>=deadline:raise RuntimeError('No idle allowed 3090 within 60 seconds')
        time.sleep(min(3,max(0,deadline-time.monotonic())))


def memory():
    import torch
    free,total=torch.cuda.mem_get_info()
    reserved=torch.cuda.memory_reserved()
    peak=torch.cuda.max_memory_reserved()
    return dict(allocated=torch.cuda.max_memory_allocated(),reserved=peak,total=total,
        headroom_bytes=min(total-peak,free+reserved-peak),gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid())


def task_logits(model,proc,rows):
    import torch
    from native_answer_rl import forward
    model.eval()
    with torch.inference_mode():
        return [dict(id=it['id'],logits=forward(model,proc,it).tolist()) for it,_,_ in rows]


def worker(run,mode):
    protocol=json.loads((run/'protocol.json').read_bytes())
    smoke=mode in ('smoke','reload')
    seed=protocol['seeds'][0] if smoke else int(mode)
    assert seed in protocol['seeds']
    frozen.SEED=seed
    rows=frozen_rows()
    if smoke:rows=rows[:8]
    uuid,raw=idle()
    import torch
    from peft import LoraConfig,get_peft_model,PeftModel
    from transformers import AutoModelForImageTextToText,AutoProcessor,set_seed
    out=run/('smoke' if smoke else str(seed))
    if mode=='reload':
        proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        proc.image_processor.max_pixels=262144
        proc.image_processor.size['longest_edge']=262144
        m=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        values=task_logits(PeftModel.from_pretrained(m,out/'adapter'),proc,rows)
        assert values==json.loads((out/'before_reload.json').read_bytes())
        save(out/'reload.json',dict(exact=True,rows=values,gpu=uuid))
        return
    if not smoke:
        gate=json.loads((run/'smoke_gate.json').read_bytes())
        assert gate['passed']
    out.mkdir(exist_ok=False)
    wall=time.monotonic()
    set_seed(seed)
    steps=math.ceil(len(rows)/8)
    ref=json.loads((Path(protocol['upstream'])/('smoke' if smoke else str(seed))/'protocol.json').read_bytes())
    order=hashlib.sha256('\n'.join(r['id'] for r,_,_ in rows).encode()).hexdigest()
    assert order==ref['order_sha256'] and ref['steps']==steps
    save(out/'protocol.json',dict(ref,model=str(MODEL),model_config_sha256=sha256(MODEL/'config.json'),gpu=uuid,before_load=raw,runner_sha256=sha256(Path(__file__))))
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
    torch.cuda.synchronize()
    stats=memory()
    stats.update(train_seconds=time.monotonic()-start,wall_seconds=time.monotonic()-wall)
    save(out/'resource.json',stats)
    model.save_pretrained(out / 'adapter')
    if smoke:
        save(out/'before_reload.json',task_logits(model,processor,rows))
    save(out / 'result.json', dict(steps=steps, samples=len(rows), smoke=smoke,
               weights_sha256=sha256(out / 'adapter/adapter_model.safetensors')))
if __name__=='__main__':
    run=Path(sys.argv[1])
    try:
        worker(run,sys.argv[2])
    except Exception as exc:
        info=dict(mode=sys.argv[2],error=repr(exc))
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():info.update(memory())
        save(run/('failure_'+sys.argv[2]+'.json'),info)
        raise
