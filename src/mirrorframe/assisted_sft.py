"""Train-only, machine-assisted multitask LoRA development experiment.

Usage: python -m mirrorframe.assisted_sft prepare|verify|train --help.
Reads accepted v3 pairs and pinned prior evaluation inputs; writes a versioned
protocol, train-only supervision and immutable single-GPU runs. Official evidence
training gates remain in train.py. No independent evidence or policy learning.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

from .io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from .expansion_diagnostic import prompt, run_id
from .overlay_diagnostic import render, free_gpus
from .paired_diagnostic import model_input, IMAGES

ROOT = Path('artifacts/assisted_sft_v1')
DATA = Path('data/annotations/assisted_reviewed_v3/pairs.jsonl')
VIEWS = Path('artifacts/tool_views/assisted_sft_v1')
SEED = 20260920
AUX_INSTRUCTION = (
    'Inspect the current image and question. Return only JSON with state containing '
    'frame (body or screen), target_box and owner_box ([xmin,ymin,xmax,ymax] in original '
    'image pixels), and body_identity (the target limb anatomical left or right). '
    'Also return semantic_answer (left, right or unknown) for the current question. '
    'Do not equate anatomical identity with screen side. Do not use Markdown.\nQuestion: '
)


def example(row, task):
    """Supervise only accepted train rows; never place target fields in the prompt."""
    if row.get('split') != 'train':
        raise ValueError('train split required')
    if row.get('label_origin') != 'machine_assisted_human_reviewed' or row.get('evidence_verified') is not False:
        raise ValueError('explicit assisted provenance required')
    review = row.get('human_review') or {}
    confirmed = review.get('confirmed_fields') or {}
    if not review.get('reviewer_id') or not confirmed.get('pair_verified') or not confirmed.get('answerable'):
        raise ValueError('confirmed human review required')
    if row.get('semantic_answer') not in ('left', 'right') or row.get('body_identity') not in ('left', 'right'):
        raise ValueError('missing assisted side label')
    for field in ('target_box', 'owner_box'):
        value = row.get(field)
        if not isinstance(value, list) or len(value) != 4 or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in value):
            raise ValueError('invalid geometry')
        if value != confirmed.get(field) or not (0 <= value[0] < value[2] and 0 <= value[1] < value[3]):
            raise ValueError('geometry differs from human confirmation')
    if row['body_identity'] != confirmed.get('identity') or row.get('frame') not in ('body', 'screen'):
        raise ValueError('identity/frame differs from accepted annotation')
    target = dict(semantic_answer=row['semantic_answer'])
    if task == 'answer':
        return prompt(dict(question=row['question']), 'C0'), target
    if task != 'state':
        raise ValueError('unsupported task')
    target = dict(state={key: row[key] for key in ('frame', 'target_box', 'owner_box', 'body_identity')}, **target)
    return AUX_INSTRUCTION + row['question'], target


def training_observations(row):
    # Extend only train rendering: frozen dev recognizer did not cover knee nouns.
    geometry_row = dict(row, question=row['question'].replace('膝盖', '腿'))
    return model_input(geometry_row, 'D')['observations']


def source_hashes():
    names = ('assisted_sft.py', 'expansion_diagnostic.py', 'overlay_diagnostic.py',
             'pose_diagnostic.py', 'paired_diagnostic.py', 'model.py', 'io.py', 'provenance.py')
    return {name: sha256(Path(__file__).with_name(name)) for name in names}


def prepare(model):
    if ROOT.exists():
        raise FileExistsError('version already exists; preserve protocol and runs')
    rows = read_jsonl(DATA)
    manifest = json.loads(DATA.with_name('manifest.json').read_text())
    if sha256(DATA) != manifest['artifact_sha256'][str(DATA)]:
        raise ValueError('accepted data hash changed')
    if Counter(r['split'] for r in rows) != {'train': 640, 'dev': 160}:
        raise ValueError('unexpected split counts')
    sources, pairs = defaultdict(set), defaultdict(list)
    for row in rows:
        sources[row['source_group']].add(row['split']); pairs[row['pair_id']].append(row)
    if any(len(v) != 1 for v in sources.values()) or len(pairs) != 400:
        raise ValueError('source leakage or wrong pairs')
    if len({r['sample_id'] for r in rows}) != 800:
        raise ValueError('duplicate sample')
    if any(len(v) != 2 or {r['frame'] for r in v} != {'body', 'screen'} for v in pairs.values()):
        raise ValueError('incomplete pair')
    for row in rows:
        if row['split'] == 'train':
            example(row, 'answer'); example(row, 'state')
        from PIL import Image
        with Image.open(safe_image(IMAGES, row['image'])) as image:
            width, height = image.size
            image.verify()
        for key in ('target_box', 'owner_box'):
            box = row[key]
            if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                raise ValueError('box outside source image')
    ROOT.mkdir(parents=True); VIEWS.mkdir(parents=True, exist_ok=False)
    training = []
    for row in sorted(rows, key=lambda r: r['sample_id']):
        if row['split'] != 'train':
            continue
        original = safe_image(IMAGES, row['image'])
        # Each source has the same input view for both questions and both tasks.
        reviewed = int(hashlib.sha256(row['pair_id'].encode()).hexdigest(), 16) % 2 == 0
        image = VIEWS/(row['sample_id']+'.png') if reviewed else original
        if reviewed:
            render(original, training_observations(row), image)
        for task in ('answer', 'state'):
            instruction, target = example(row, task)
            training.append(dict(sample_id=row['sample_id'], source_group=row['source_group'],
                split='train', task=task, view='reviewed' if reviewed else 'original', image=str(image),
                image_sha256=sha256(image), prompt=instruction, target=target,
                label_origin=row['label_origin'], evidence_verified=False))
    random.Random(SEED).shuffle(training)
    write_jsonl(ROOT/'train.jsonl', training)
    # Evaluation is pinned to previously evaluated pixels/prompts, never regenerated tools.
    inputs = {}
    for folder in ('artifacts/fixed_tool_v1', 'artifacts/expansion_eval_v1'):
        parent = Path(folder)
        source = json.loads((parent/'inputs.json').read_text())
        tools = {r['sample_id']: r for r in read_jsonl(parent/'results/tools.jsonl')}
        for sid, item in source.items():
            if item['split'] != 'dev':
                continue
            if sid in inputs:
                raise ValueError('overlapping prior dev batches')
            tool = tools[sid]
            inputs[sid] = dict(sample_id=sid, question=item['question'], image=item['image'],
                image_sha256=item['image_sha256'], review_image=item['review_image'],
                review_sha256=item['review_sha256'], tool_image=tool['view_path'],
                tool_sha256=tool['view_sha256'], prompt_sha256=item['prompt_sha256']['C0'],
                base_results=str(parent/'results'))
    if set(inputs) != {r['sample_id'] for r in rows if r['split'] == 'dev'}:
        raise ValueError('dev coverage mismatch')
    write_json(ROOT/'eval_inputs.json', inputs)
    from .provenance import snapshot
    provenance = snapshot(ROOT/'preparation', model)
    protocol = dict(name='assisted_sft_v1', frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256=source_hashes(), data_sha256=sha256(DATA), train_sha256=sha256(ROOT/'train.jsonl'),
        eval_sha256=sha256(ROOT/'eval_inputs.json'), model=str(Path(model).resolve()),
        model_download=json.loads((Path(model)/'.spatialframe-download.json').read_text()), provenance=provenance,
        seed=SEED, epochs=1, micro_batch=1, gradient_accumulation=8, optimizer_steps=160,
        learning_rate=1e-4, warmup_steps=8, schedule='linear decay after warmup', weight_decay=0.01,
        lora_rank=8, lora_alpha=16, lora_dropout=0, max_pixels=262144, max_new_tokens=64,
        gradient_checkpointing=True, dtype='bfloat16', train_records=len(training),
        tasks=dict(Counter(r['task'] for r in training)), views=dict(Counter(r['view'] for r in training)),
        evaluation_groups=['C0', 'CR', 'CT'], checkpoint_selection='final only; no dev-based tuning',
        scope='One-seed assisted multitask SFT development; no independent final or dynamic policy',
        attribution='Combined answer/state supervision and mixed-view training; no claim of isolated auxiliary-task gain without an answer-only training ablation',
        evidence_verified=False, resume_supported=False)
    write_json(ROOT/'protocol.json', protocol)
    return verify()


def verify():
    protocol = json.loads((ROOT/'protocol.json').read_text())
    if protocol['source_sha256'] != source_hashes():
        raise ValueError('source changed after freeze')
    for path, expected in [(DATA, protocol['data_sha256']), (ROOT/'train.jsonl', protocol['train_sha256']),
                           (ROOT/'eval_inputs.json', protocol['eval_sha256'])]:
        if sha256(path) != expected:
            raise ValueError('frozen data changed')
    for row in read_jsonl(ROOT/'train.jsonl'):
        if row['split'] != 'train' or sha256(row['image']) != row['image_sha256']:
            raise ValueError('training input changed')
    for row in json.loads((ROOT/'eval_inputs.json').read_text()).values():
        for image, digest in [('image','image_sha256'),('review_image','review_sha256'),('tool_image','tool_sha256')]:
            if sha256(row[image]) != row[digest]:
                raise ValueError('evaluation pixels changed')
        if hashlib.sha256(prompt(row,'C0').encode()).hexdigest() != row['prompt_sha256']:
            raise ValueError('evaluation prompt changed')
    if json.loads((Path(protocol['model'])/'.spatialframe-download.json').read_text()) != protocol['model_download']:
        raise ValueError('model manifest changed')
    import importlib.metadata
    for name, version in protocol['provenance']['packages'].items():
        if version is not None and importlib.metadata.version(name) != version:
            raise ValueError('dependency changed: '+name)
    for item in protocol['provenance']['weight_files']:
        stat = (Path(protocol['model'])/item['name']).stat()
        if stat.st_size != item['bytes'] or stat.st_mtime_ns != item['mtime_ns']:
            raise ValueError('model weight metadata changed')
    return protocol


def train(smoke=False):
    protocol = verify()
    output = Path('artifacts/runs')/run_id('assisted_sft_smoke' if smoke else 'assisted_sft')
    output.mkdir(parents=True)
    write_json(ROOT/('smoke_execution.json' if smoke else 'execution.json'), dict(path=str(output),status='starting'))
    index = ROOT/('smoke_execution.json' if smoke else 'execution.json')
    try:
        began = time.monotonic()
        while True:
            available, raw = free_gpus()
            if available: break
            if time.monotonic()-began >= 60: raise RuntimeError('GPU unavailable after60s; no background waiter')
            time.sleep(min(10, max(0,60-(time.monotonic()-began))))
        gpu, uuid = available[0]; os.environ['CUDA_VISIBLE_DEVICES'] = uuid
        write_json(output/'gpu.json',dict(index=gpu,uuid=uuid,before_load=raw))
        from .provenance import snapshot
        write_json(output/'config.json',dict(protocol=protocol,protocol_sha256=sha256(ROOT/'protocol.json'),
            provenance=snapshot(output,protocol['model']),smoke=smoke))
        import torch
        from PIL import Image
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed
        set_seed(protocol['seed']); torch.set_num_threads(4)
        processor = AutoProcessor.from_pretrained(protocol['model'],local_files_only=True)
        processor.image_processor.max_pixels=protocol['max_pixels']
        processor.image_processor.size['longest_edge']=protocol['max_pixels']
        model=AutoModelForImageTextToText.from_pretrained(protocol['model'],local_files_only=True,
            dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        targets=[name for name,module in model.named_modules() if 'language_model' in name and
            name.rsplit('.',1)[-1] in {'q_proj','k_proj','v_proj','o_proj','in_proj_qkv'} and isinstance(module,torch.nn.Linear)]
        if not targets: raise ValueError('no supported LoRA projections')
        model=get_peft_model(model,LoraConfig(r=protocol['lora_rank'],lora_alpha=protocol['lora_alpha'],
            lora_dropout=0,target_modules=targets,task_type='CAUSAL_LM'))
        model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads(); model.train()
        params=[p for p in model.parameters() if p.requires_grad]
        if any(p.requires_grad for n,p in model.named_parameters() if 'visual' in n):
            raise ValueError('vision encoder must be frozen')
        optimizer=torch.optim.AdamW(params,lr=protocol['learning_rate'],weight_decay=protocol['weight_decay'])
        rows=read_jsonl(ROOT/'train.jsonl'); rows=rows[:8] if smoke else rows
        accumulation=protocol['gradient_accumulation']; optimizer.zero_grad(set_to_none=True)
        started=time.perf_counter(); tokens=0; losses=[]
        with (output/'steps.jsonl').open('x') as stream:
            for i,row in enumerate(rows):
                with Image.open(row['image']) as source: image=source.convert('RGB')
                user=dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=row['prompt'])])
                answer=dict(role='assistant',content=[dict(type='text',text=json.dumps(row['target'],ensure_ascii=False))])
                prefix=processor.apply_chat_template([user],tokenize=True,add_generation_prompt=True,
                    enable_thinking=False,return_dict=True,return_tensors='pt')
                batch=processor.apply_chat_template([user,answer],tokenize=True,add_generation_prompt=False,
                    enable_thinking=False,return_dict=True,return_tensors='pt').to(model.device)
                length=prefix['input_ids'].shape[1]
                if not torch.equal(batch['input_ids'][0,:length].cpu(),prefix['input_ids'][0]):
                    raise ValueError('unsafe assistant masking')
                labels=batch['input_ids'].clone(); labels[:,:length]=-100
                count=int((labels!=-100).sum()); tokens+=count
                if count==0: raise ValueError('empty assistant target')
                loss=model(**batch,labels=labels).loss
                if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
                (loss/accumulation).backward(); losses.append(float(loss.detach()))
                stepped=(i+1)%accumulation==0
                if stepped:
                    step=(i+1)//accumulation
                    factor=min(step/protocol['warmup_steps'],max(0,(protocol['optimizer_steps']-step)/(protocol['optimizer_steps']-protocol['warmup_steps'])))
                    for group in optimizer.param_groups: group['lr']=protocol['learning_rate']*factor
                    torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True); optimizer.step(); optimizer.zero_grad(set_to_none=True)
                record=dict(micro_step=i+1,sample_id=row['sample_id'],task=row['task'],loss=losses[-1],
                    supervised_tokens=count,optimizer_step=(i+1)//accumulation,seconds=time.perf_counter()-started)
                stream.write(json.dumps(record)+'\n');stream.flush()
                if stepped:
                    write_json(output/'status.json',dict(status='training',**record)); print(json.dumps(record),flush=True)
        if len(rows)%accumulation: raise ValueError('incomplete accumulation window')
        model.save_pretrained(output/'adapter'); processor.save_pretrained(output/'adapter')
        adapter={str(p.relative_to(output)):sha256(p) for p in sorted((output/'adapter').glob('*')) if p.is_file()}
        summary=dict(status='smoke_complete' if smoke else 'training_complete',micro_steps=len(rows),
            optimizer_steps=len(rows)//accumulation,supervised_tokens=tokens,seconds=time.perf_counter()-started,
            mean_loss=sum(losses)/len(losses),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            trainable_parameters=sum(p.numel() for p in params),lora_targets=targets,adapter_sha256=adapter,
            evidence_verified=False,evaluation_complete=False)
        write_json(output/'training.json',summary);write_json(output/'status.json',summary)
        write_json(index,dict(path=str(output),**summary))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc)))
        write_json(index,dict(path=str(output),status='failed',error=repr(exc)))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','verify','train'])
    parser.add_argument('--model',default='/root/nas/model/Qwen3.5-4B')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare': print(json.dumps(prepare(args.model),ensure_ascii=False))
    elif args.action=='verify': print(json.dumps(dict(verified=bool(verify()))))
    else: train(args.smoke)
