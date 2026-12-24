"""Extract frozen Qwen3.5 features and constrained RGB answers, one question per row.

Use scripts/v5_job.sh or run on one card with --model DIR --data DIR --out NEW.
Reads only public/{train,dev}.jsonl and PNGs. Each worker takes a disjoint slice,
writing CPU feature shards and manifests for v5_probe.py. No paired context.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

COLORS = frozenset(('red', 'blue', 'green', 'yellow'))
WORDS = (('back', 'front'), ('left', 'right'))


def questions(roles):
    if len(roles) != 3 or len(set(roles)) != 3 or not set(roles) <= COLORS:
        raise ValueError('expected three different colors')
    return [
        f'The white arrows on the car roofs show their forward directions. '
        f'Imagine standing at the center of the {o} car, facing parallel to the '
        f'arrow on the {h} car in the same direction. '
        f'Is the {roles[2]} car {phrase}? Answer with exactly one word: {options}.'
        for phrase, options in [('in front of you or behind you', 'front or back'),
                                ('on your left or on your right', 'left or right')]
        for o in roles[:2] for h in roles[:2]
    ]


def read_public(data, split, limit):
    if split not in ('train', 'dev') or limit < 0:
        raise ValueError('invalid split/limit')
    lines = (data / 'public' / (split + '.jsonl')).read_text().splitlines()
    rows = [json.loads(s) for s in lines]
    if limit > len(rows) or not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('short or duplicated public input')
    for r in rows:
        if set(r) != {'image', 'roles', 'id', 'group'}:
            raise ValueError('unexpected public fields')
        if (data/r['image']).resolve().parent != (data/'images').resolve():
            raise ValueError('unexpected image location')
        questions(r['roles'])
    return rows[:limit or None]


def partition(rows, rank, count):
    if not 0 <= rank < count <= len(rows):
        raise ValueError('invalid worker count')
    return rows[len(rows)*rank//count:len(rows)*(rank+1)//count]


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'data', 'out'):
        ap.add_argument('--'+arg, required=True, type=Path)
    ap.add_argument('--split', choices=['train', 'dev', 'both'], default='both')
    ap.add_argument('--train', type=int, default=0)
    ap.add_argument('--dev', type=int, default=0)
    ap.add_argument('--batch', type=int, default=2, help='scenes per batch, eight independent prompts each')
    ap.add_argument('--rank', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error('positive batch size required')
    splits = ['train', 'dev'] if args.split == 'both' else [args.split]
    work = {s: partition(read_public(args.data, s, getattr(args,s)), args.rank, args.workers) for s in splits}
    tag = f'part-{args.rank:03d}'
    for s in work:
        root = args.out/s
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        (root/(tag+'.start')).touch(exist_ok=False)
    start = time.monotonic()
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    if torch.cuda.device_count() < 1:
        raise RuntimeError('missing accelerator')
    torch.cuda.set_device(0)
    torch.manual_seed(20261224)
    torch.set_num_threads(2)
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    ids = [proc.tokenizer.encode(w,add_special_tokens=False) for pair in WORDS for w in pair]
    if any(len(v) != 1 for v in ids) or len({v[0] for v in ids}) != 4:
        raise ValueError('expected four distinct single-token answers')
    files = ('config.json','model.safetensors.index.json','tokenizer.json','chat_template.jinja',
             'preprocessor_config.json','resource_verification_TASK001_a2.json')
    binding = dict(code=file_hash(Path(__file__)), files={f:file_hash(args.model/f) for f in files},
                   torch=str(torch.__version__),transformers=transformers.__version__, words=WORDS, tokens=ids,
                   dtype='bfloat16', attention='eager', thinking=False)
    fingerprint = sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
    print('model binding',fingerprint,'device',torch.cuda.get_device_name(),flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='eager'
    ).eval().to('cuda')
    with torch.inference_mode():
        weight = model.get_output_embeddings().weight[[v[0] for v in ids]].float()
        torch.cuda.synchronize()
        loaded = time.monotonic()-start
        print('loaded seconds',loaded,flush=True)
        for split, rows in work.items():
            t0=time.monotonic()
            hashes, features, answers, scores = {}, [], [], []
            for offset in range(0,len(rows),args.batch):
                texts, images = [], []
                for r in rows[offset:offset+args.batch]:
                    path=args.data/r['image']
                    hashes[r['id']]=file_hash(path)
                    with Image.open(path) as im:
                        image=im.convert('RGB')
                    for q in questions(r['roles']):
                        chat=[dict(role='user',content=[{'type':'image'},{'type':'text','text':q}])]
                        texts.append(proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,
                                                             enable_thinking=False))
                        images.append(image)
                inputs=proc(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
                if not inputs['attention_mask'][:,-1].all():
                    raise ValueError('padding at readout')
                x=model.model(**inputs,use_cache=False).last_hidden_state[:,-1,:].float()
                if not torch.isfinite(x).all():
                    raise ValueError('nonfinite features')
                x=x.reshape(-1,2,4,x.shape[-1])
                # Read each question's own word pair from the frozen output embedding.
                y=torch.stack([x[:,a] @ weight[2*a:2*a+2].T for a in range(2)],dim=1)
                if not torch.isfinite(y).all():
                    raise ValueError('nonfinite word scores')
                features.append(x.cpu())
                answers.append(y.argmax(dim=-1).cpu())
                scores.extend(y.cpu().tolist())
                n=min(offset+args.batch,len(rows))
                print(split, args.rank,n,len(rows),round(time.monotonic()-t0,3),flush=True)
            out=args.out/split
            payload=dict(ids=[r['id'] for r in rows],features=torch.cat(features),direct=torch.cat(answers),
                         binding=fingerprint)
            path=out/(tag+'.pt')
            tmp=path.with_suffix('.tmp')
            torch.save(payload,tmp)
            tmp.replace(path)
            record=dict(binding=binding, fingerprint=fingerprint, sha256=file_hash(path),
                        images=hashes, ids=payload['ids'], raw_word_logits=scores,
                        public_sha256=file_hash(args.data/'public'/(split+'.jsonl')), batch=args.batch,
                        questions=8*len(rows), seconds=time.monotonic()-t0, load_seconds=loaded,
                        device=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated())
            path.with_suffix('.json').write_text(json.dumps(record,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
