"""Run the frozen visual SFT matrix on actual accepted question inputs.

Usage: python -m mirrorframe.visual_sft_eval --questions DIR --views JSONL
--protocol JSON --adapter DIR --group V640 --output NEW_DIR --gpu-uuid UUID.
One checkpoint is loaded once for all its declared variants. Labels are never
opened by this entrypoint; scoring is a separate visual_sft_report operation.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from .io import read_jsonl, sha256, write_json
from .input_variants import parse
from .visual_questions import load
from .visual_training_prep import MATRIX
from .visual_prep_smoke import answer_prompt

SPLITS = ('calibration', 'old_dev', 'new_eval')


def unique(rows, key='question_id'):
    indexed = {r[key]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError('duplicate ' + key)
    return indexed


def checkpoint_identity(adapter):
    root = Path(adapter).resolve()
    required = ('adapter_config.json', 'adapter_model.safetensors')
    if not all((root/n).is_file() for n in required):
        raise ValueError('missing final adapter files')
    return dict(path=str(root), sha256={n: sha256(root/n) for n in required})


def payload(row, observation, variant):
    """Allowlist only the selected image and generated current-question prompt."""
    if observation['question_id'] != row['question_id'] or observation['question_version'] != row['question_version']:
        raise ValueError('stale observation')
    view = observation['views'][variant]
    prompt = answer_prompt(row['question'], view['coordinates'])
    if view['prompt'] != prompt:
        raise ValueError('prompt differs from frozen current question')
    return dict(image=view['image'], prompt=prompt)


def prepared(questions, views_path, protocol_path, group, variants=None, splits=SPLITS):
    manifest, rows = load(questions)
    protocol = json.loads(Path(protocol_path).read_text())
    if protocol['question_manifest_sha256'] != sha256(Path(questions)/'manifest.json'):
        raise ValueError('protocol question identity mismatch')
    if protocol.get('evaluation_matrix') != MATRIX:
        raise ValueError('evaluation matrix changed')
    if protocol.get('max_pixels') != 262144 or protocol.get('max_new_tokens') != 256 or protocol.get('do_sample') is not False:
        raise ValueError('frozen inference settings changed')
    selected = MATRIX[group] if variants is None else list(variants)
    if not selected or len(set(selected)) != len(selected) or any(v not in MATRIX[group] for v in selected):
        raise ValueError('variant outside frozen matrix')
    if not splits or any(s not in SPLITS for s in splits):
        raise ValueError('evaluation split not allowed')
    items = [r for r in rows if r['split'] in splits]
    if not items or not all(r['accepted'] is True for r in items):
        raise ValueError('evaluation includes unaccepted questions')
    observations = unique(read_jsonl(views_path))
    for item in items:
        for variant in selected:
            request = payload(item, observations[item['question_id']], variant)
            if sha256(request['image']) != observations[item['question_id']]['views'][variant]['image_sha256']:
                raise ValueError('changed view pixels')
        obs = observations[item['question_id']]
        if sha256(obs['execution_file']) != obs['execution_sha256']:
            raise ValueError('changed actual tool record')
    return protocol, items, observations, selected


def gpu_available(uuid):
    """Require the assigned UUID to be idle immediately before loading."""
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    assigned = [line.split(',') for line in raw.splitlines() if line.split(',')[0].strip() == uuid]
    if len(assigned) != 1 or any(line.split(',')[0].strip() == uuid for line in processes.splitlines()):
        raise RuntimeError('assigned GPU absent or has a live compute process')
    if int(assigned[0][1]) >= 1000 or int(assigned[0][2]) >= 5:
        raise RuntimeError('assigned GPU is not idle')
    return dict(gpus=raw, processes=processes)


def run(args):
    os.chdir(Path(args.resource_root).resolve())
    protocol, items, views, variants = prepared(args.questions, args.views, args.protocol, args.group, args.variants, args.splits)
    adapter = checkpoint_identity(args.adapter)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = dict(group=args.group, variants=variants, splits=args.splits,
                  questions=str(Path(args.questions).resolve()), views=str(Path(args.views).resolve()),
                  resource_root=str(Path.cwd()),
                  protocol=str(Path(args.protocol).resolve()), protocol_sha256=sha256(args.protocol),
                  question_manifest_sha256=sha256(Path(args.questions)/'manifest.json'),
                  views_sha256=sha256(args.views), adapter=adapter, settings=protocol,
                  host=socket.gethostname(), pid=os.getpid(), gpu_uuid=args.gpu_uuid,
                  source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  expected_records=len(items)*len(variants), resume_supported=False, evidence_verified=False)
    write_json(out/'config.json', config)
    write_json(out/'status.json', dict(status='starting', completed=0))
    count = 0
    try:
        config['gpu_before_load'] = gpu_available(args.gpu_uuid)
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_uuid
        from .model import HFPolicy
        from .provenance import snapshot
        import torch
        torch.set_num_threads(4)
        torch.manual_seed(protocol['seed'])
        config['provenance'] = snapshot(out, protocol['model'])
        tick = time.perf_counter()
        model = HFPolicy(protocol['model'], adapter=adapter['path'], max_pixels=262144, max_new_tokens=256)
        config['model_load_seconds'] = time.perf_counter()-tick
        write_json(out/'config.json', config)
        with (out/'predictions.jsonl').open('x') as stream:
            for item in items:
                obs = views[item['question_id']]
                for variant in variants:
                    request = payload(item, obs, variant)
                    raw = model.generate([request['image']], request['prompt'])
                    answer, reason = parse(raw['text'], 'C0')
                    row = dict(question_id=item['question_id'], group=args.group, variant=variant,
                               question_version=item['question_version'], model_input=request,
                               image_sha256=obs['views'][variant]['image_sha256'],
                               execution_key=obs['execution_key'], execution_sha256=obs['execution_sha256'],
                               fallback=obs['views'][variant]['fallback'], raw=raw,
                               semantic_answer=answer, reason=reason, evidence_verified=False)
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n'); stream.flush()
                    count += 1
                    write_json(out/'status.json', dict(status='running', completed=count, total=config['expected_records']))
                    print(args.group, variant, count, item['question_id'], answer, flush=True)
        write_json(out/'status.json', dict(status='complete', completed=count,
                    raw_sha256=sha256(out/'predictions.jsonl')))
    except BaseException as exc:
        write_json(out/'status.json', dict(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                   completed=count, error=repr(exc), partial_raw_preserved=True))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('questions', 'views', 'protocol', 'adapter', 'group', 'output', 'gpu-uuid'):
        parser.add_argument('--'+name, required=True, choices=list(MATRIX) if name == 'group' else None)
    parser.add_argument('--variants', nargs='+')
    parser.add_argument('--splits', nargs='+', default=list(SPLITS), choices=SPLITS)
    parser.add_argument('--resource-root', default='.', help='Readonly root for relative cached image/tool paths')
    run(parser.parse_args())
