"""Run frozen BASE/SFT original-order validation; usage: eval_native_sft_v1.py NEW_OUTPUT.

Reads native_official_v3 val, original images and the completed native SFT adapter.
Writes protocols and separate per-model option logits; joins gold only for scoring.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

from annotation.native_official import rows, score
from mirrorframe.io import sha256, write_json
from mirrorframe.overlay_diagnostic import free_gpus

DATA = Path('data/annotations/native_official_v3')
TRAIN = Path('artifacts/runs/native_sft_v1_20261120T145921Z_pengxingchen-91/train')
RELEASE = Path('data/annotations/native_final_review_v2/manifest.json')


def evaluate(out):
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    frozen = json.loads(RELEASE.read_text())['evaluation']
    for name in ('val_inputs.jsonl', 'val_gold.jsonl'):
        if sha256(DATA / name) != frozen[name]:
            raise ValueError(name)
    data = rows(DATA / 'val_inputs.jsonl')
    identity = {r['id']: r['image_sha256'] for r in rows(DATA / 'sources.jsonl') if r['split'] == 'val'}
    if len(data) != 556 or len(identity) != 556 or {r['id'] for r in data} != identity.keys():
        raise ValueError('Invalid validation identities')
    result = json.loads((TRAIN / 'result.json').read_text())
    adapter = TRAIN / 'adapter'
    if result['smoke'] or result['steps'] != 281 or result['samples'] != 2247 or sha256(
            adapter / 'adapter_model.safetensors') != result['weights_sha256']:
        raise ValueError('Invalid final adapter')
    train_config = json.loads((TRAIN / 'protocol.json').read_text())
    base = Path(train_config['model'])
    if sha256(base / 'config.json') != train_config['model_config_sha256']:
        raise ValueError('Base config changed')
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.image_processor.max_pixels = train_config['max_pixels']
    processor.image_processor.size['longest_edge'] = train_config['max_pixels']
    tokens = [processor.tokenizer.encode(letter, add_special_tokens=False) for letter in 'ABCD']
    if any(len(ids) != 1 for ids in tokens) or len({t[0] for t in tokens}) != 4:
        raise ValueError('Option letters must be distinct single tokens')
    available, raw = free_gpus()
    busy = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
                                   '--format=csv,noheader'], text=True).splitlines()
    gpu = next((uid for _, uid in available if uid not in busy), None)
    if gpu is None:
        raise RuntimeError('No idle GPU available')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'protocol.json', dict(gpu=gpu, before_load=raw, train=str(TRAIN),
               adapter=result, evaluation={k:v for k,v in frozen.items() if k.startswith('val_')},
               runner_sha256=sha256(Path(__file__)), base=str(base), token_ids=tokens,
               max_pixels=train_config['max_pixels'], readout='highest valid letter logit; first on ties'))
    model = AutoModelForImageTextToText.from_pretrained(base, local_files_only=True,
            dtype=torch.bfloat16, device_map={'':0}, attn_implementation='sdpa')
    for arm in ('base','sft'):
        if arm == 'sft':
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        model.eval()
        with (out / f'{arm}.jsonl').open('x') as stream, torch.inference_mode():
            for row in data:
                content = Path(row['image']).read_bytes()
                if hashlib.sha256(content).hexdigest() != identity[row['id']]:
                    raise ValueError(row['id'])
                with Image.open(io.BytesIO(content)) as im:
                    image = im.convert('RGB')
                options = row['options']
                prompt = '\n'.join([row['question'], *options, 'Answer with the option letter only.'])
                user = dict(role='user', content=[dict(type='image', image=image), dict(type='text', text=prompt)])
                batch = processor.apply_chat_template([user], tokenize=True, add_generation_prompt=True,
                        enable_thinking=False, return_dict=True, return_tensors='pt').to(model.device)
                logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0,-1]
                values = logits[[t[0] for t in tokens[:len(options)]]].float()
                if not torch.isfinite(values).all():
                    raise ValueError('Nonfinite option logits')
                index = int(values.argmax())
                print(json.dumps(dict(id=row['id'], shift=0, prediction='ABCD'[index],
                      option=options[index], logits=values.tolist())), file=stream, flush=True)
    gold = rows(DATA / 'val_gold.jsonl')
    write_json(out / 'scores.json', {a:score(gold,rows(out / f'{a}.jsonl')) for a in ('base','sft')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    evaluate(parser.parse_args().output)
