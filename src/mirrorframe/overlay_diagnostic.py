"""Frozen numeric-prompt versus raster-overlay development experiment.

Usage: python -m mirrorframe.overlay_diagnostic prepare|run --help. Reads accepted
pairs, original images and local model; writes a protocol/input manifest, exact
deterministic PNG overlays and a fresh immutable run. No gold enters inference.
Rendering is geometric experimental preprocessing, not generative image editing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import uuid

from PIL import Image, ImageDraw

from .io import read_jsonl, safe_image, sha256, write_json
from .paired_diagnostic import DATA, IMAGES, CONFIG, INSTRUCTION, model_input, parse, select
from .provenance import snapshot

ROOT = Path('artifacts/overlay_diagnostic_v1')
VIEWS = Path('artifacts/tool_views/overlay_diagnostic_v1')
SCHEMA = (
    "Answer the current question using the image and any supplied observations. "
    "Body side means the subject's own anatomical side, not the viewer's side; "
    "image side means left or right in the displayed image. "
    "Coordinates are original-image pixels, with origin at the top-left; x increases to the right "
    "and y increases downward. Boxes are [x_min,y_min,x_max,y_max]. "
    "When present, target_box is the region of the body part asked about, and subject_box "
    "is the person to whom that part belongs. anonymous_anchors are the two shoulder points "
    "for hand/shoulder questions, or the two hip points for foot/leg/shoe/hip questions. "
    "If colored marks are present, the red outline marks that same target, the blue outline "
    "marks that same subject, and the two yellow dots mark those same anonymous anchors. "
    "The dots have no anatomical left/right labels; neither their order nor their color "
    "identifies an anatomical side. Marks and coordinates are supplied observations, not answer labels. "
    "Return only a JSON object with exactly one field semantic_answer, whose value is left, "
    "right, or unknown. Use unknown if evidence is insufficient. Do not use Markdown, backticks, "
    "code fences, explanations, or thinking text. Your response must start with { and end with }.\n"
)
RULE = (
    "For a question asking the target's IMAGE side relative to the midpoint of the two "
    "shoulders or hips, compute target_x=(target_box[0]+target_box[2])/2 and "
    "anchor_x=(anonymous_anchors[0][0]+anonymous_anchors[1][0])/2. "
    "If target_x < anchor_x answer left; if target_x > anchor_x answer right; "
    "if equal answer unknown. Apply this coordinate rule only to IMAGE-side questions. "
    "For BODY-side questions, identify the subject's anatomical limb from the image; "
    "do not substitute the image-side comparison for anatomical identity.\n"
)
GROUPS = {
    'A': dict(text='A', image='A', instruction=INSTRUCTION, label='原图／原提示（复跑）'),
    'D': dict(text='D', image='A', instruction=INSTRUCTION, label='数值框点／原提示（复跑）'),
    'V0': dict(text='A', image='A', instruction=SCHEMA, label='原图／字段与图例说明'),
    'T': dict(text='D', image='A', instruction=SCHEMA, label='数值框点／字段与图例说明'),
    'R': dict(text='D', image='A', instruction=SCHEMA + RULE, label='数值框点／说明＋画面比较规则'),
    'VB': dict(text='A', image='B', instruction=SCHEMA, label='红色目标框叠图／说明'),
    'VC': dict(text='A', image='C', instruction=SCHEMA, label='目标＋蓝色主体框叠图／说明'),
    'VD': dict(text='A', image='D', instruction=SCHEMA, label='目标＋主体＋黄色匿名点叠图／说明'),
    'H': dict(text='D', image='D', instruction=SCHEMA, label='相同完整叠图＋数值框点／说明'),
}
COMPARISONS = [('A', 'D'), ('A', 'V0'), ('D', 'T'), ('T', 'R'),
               ('V0', 'VB'), ('VB', 'VC'), ('VC', 'VD'), ('V0', 'VD'),
               ('A', 'VD'), ('D', 'VD'), ('T', 'VD'), ('T', 'H'), ('VD', 'H')]
STYLE = dict(target=[229, 57, 53], subject=[33, 150, 243], anchor=[255, 204, 0],
             line_width='max(2, round(min(width,height)/256))',
             radius='max(3, round(min(width,height)/128))', box_fills=False,
             point_border='black, 1 pixel', order=['subject', 'target', 'anchors'])


def render(image_path, observations, destination):
    """Draw only supplied geometry; preserve dimensions and all other RGB pixels."""
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    draw = ImageDraw.Draw(image)
    width = max(2, round(min(image.size)/256))
    radius = max(3, round(min(image.size)/128))
    for key, color in [('subject_box', STYLE['subject']), ('target_box', STYLE['target'])]:
        if key in observations:
            draw.rectangle(tuple(observations[key]), outline=tuple(color), width=width)
    for x, y in observations.get('anonymous_anchors', []):
        draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                     fill=tuple(STYLE['anchor']), outline='black', width=1)
    image.save(destination, format='PNG')


def prompt(row, group):
    spec = GROUPS[group]
    return spec['instruction'] + json.dumps(model_input(row, spec['text']), ensure_ascii=False, allow_nan=False)


def source_hashes():
    # Freeze inference dependencies; a later independent report cannot change model inputs.
    return {name: sha256(Path(__file__).with_name(name)) for name in
            ('overlay_diagnostic.py', 'paired_diagnostic.py', 'model.py', 'io.py', 'provenance.py')}


def prepare(model):
    if (ROOT/'protocol.json').exists():
        raise FileExistsError('protocol already frozen; use verify, never overwrite')
    ROOT.mkdir(parents=True, exist_ok=True)
    VIEWS.mkdir(parents=True, exist_ok=False)
    rows = read_jsonl(DATA)
    inputs, rendered = {}, {}
    for row in select(rows, 'smoke') + select(rows, 'dev'):
        original = safe_image(IMAGES, row['image'])
        images = {'A': dict(path=str(original.relative_to(Path.cwd())), sha256=sha256(original))}
        for group in 'BCD':
            observations = model_input(row, group)['observations']
            key = hashlib.sha256((images['A']['sha256'] + json.dumps(observations, sort_keys=True)).encode()).hexdigest()
            out = VIEWS/(key + '.png')
            if key not in rendered:
                render(original, observations, out)
                with Image.open(original) as a, Image.open(out) as b:
                    if a.size != b.size:
                        raise ValueError('render changed image dimensions')
                    # Save a measurable occlusion fraction for review.
                    import numpy as np
                    changed = float(np.any(np.array(a.convert('RGB')) != np.array(b), axis=2).mean())
                rendered[key] = dict(path=str(out), sha256=sha256(out), changed_pixel_fraction=changed)
            images[group] = rendered[key]
        inputs[row['sample_id']] = dict(images=images, groups={
            g: dict(prompt_sha256=hashlib.sha256(prompt(row, g).encode()).hexdigest(), image=spec['image'])
            for g, spec in GROUPS.items()})
    write_json(ROOT/'inputs.json', dict(samples=inputs, rendered_count=len(rendered), images_in_git=False))
    protocol = dict(CONFIG, protocol='overlay_diagnostic_v1', groups=GROUPS, comparisons=COMPARISONS,
                    style=STYLE, data_sha256=sha256(DATA), input_manifest_sha256=sha256(ROOT/'inputs.json'),
                    source_sha256=source_hashes(), frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    model=str(Path(model).resolve()),
                    model_download=json.loads((Path(model)/'.spatialframe-download.json').read_text()),
                    scope='Previously exposed assisted dev; no independent final or training claim.',
                    selection={s:[r['sample_id'] for r in select(rows,s)] for s in ('smoke','dev')},
                    smoke_gate='all 9 groups x first 2 sorted train pairs; no inference/format failure; accuracy not a gate',
                    primary='VD versus V0: pair accuracy and overall accuracy; A versus VD is practical baseline comparison',
                    secondary='predeclared comparisons, body/screen, source_group bootstrap 2000 seed 20260920; descriptive multiple comparisons',
                    freeze='No prompt/style/sample tuning after dev results; all results including failures retained.',
                    image_preprocessing='Original RGB or deterministic same-size PNG geometric overlay; one image per question.',
                    output='Strict original v3 JSON parser; no reasoning output, greedy, 64 new tokens.',
                    full_runs_synced_to_git=False)
    write_json(ROOT/'protocol.json', protocol)
    return verify()


def verify():
    protocol = json.loads((ROOT/'protocol.json').read_text())
    if protocol['groups'] != GROUPS or protocol['style'] != STYLE or protocol['source_sha256'] != source_hashes():
        raise ValueError('frozen source/prompt/style changed')
    if protocol['data_sha256'] != sha256(DATA) or protocol['input_manifest_sha256'] != sha256(ROOT/'inputs.json'):
        raise ValueError('data/input manifest changed')
    inputs = json.loads((ROOT/'inputs.json').read_text())['samples']
    rows = read_jsonl(DATA)
    checked = set()
    for split in ('smoke', 'dev'):
        selected = select(rows, split)
        if [r['sample_id'] for r in selected] != protocol['selection'][split]:
            raise ValueError('selection mismatch')
        for row in selected:
            item = inputs[row['sample_id']]
            for spec in item['images'].values():
                if spec['path'] not in checked:
                    if sha256(spec['path']) != spec['sha256']:
                        raise ValueError('image hash mismatch')
                    checked.add(spec['path'])
            for g in GROUPS:
                if item['groups'][g]['prompt_sha256'] != hashlib.sha256(prompt(row, g).encode()).hexdigest():
                    raise ValueError('prompt mismatch')
    return dict(verified=True, samples=len(inputs), distinct_images=len(checked), protocol_sha256=sha256(ROOT/'protocol.json'))


def rebuild_views():
    """Recreate missing ignored PNGs after Git migration, checking frozen hashes."""
    inputs = json.loads((ROOT/'inputs.json').read_text())['samples']
    VIEWS.mkdir(parents=True, exist_ok=True)
    for row in read_jsonl(DATA):
        if row['sample_id'] not in inputs:
            continue
        item = inputs[row['sample_id']]
        for group in 'BCD':
            spec = item['images'][group]
            destination = Path(spec['path'])
            if not destination.exists():
                temporary = destination.with_suffix('.rebuild.png')
                render(item['images']['A']['path'], model_input(row,group)['observations'], temporary)
                if sha256(temporary) != spec['sha256']:
                    raise ValueError('recreated PNG differs; preserve file for investigation')
                temporary.rename(destination)
    return verify()


def free_gpus():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    available = []
    for line in raw.strip().splitlines():
        index, uid, memory, utilization = [x.strip() for x in line.split(',')]
        if int(memory) < 1000 and int(utilization) < 10:
            available.append((index, uid))
    return available, raw


def run(wait_seconds):
    verified = verify()
    protocol = json.loads((ROOT/'protocol.json').read_text())
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + re.sub(r'[^a-zA-Z0-9_-]', '-', socket.gethostname()) + '_overlay_' + uuid.uuid4().hex[:8]
    output = Path('artifacts/runs')/run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(ROOT/'execution.json', dict(path=str(output), status='waiting_gpu', protocol_sha256=verified['protocol_sha256']))
    start = time.monotonic()
    while True:
        available, raw_gpu = free_gpus()
        write_json(output/'status.json', dict(status='waiting_gpu', observed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), gpu=raw_gpu))
        if available:
            break
        print('WAIT_GPU', raw_gpu.replace('\n', '; '), flush=True)
        if time.monotonic()-start >= wait_seconds:
            write_json(output/'status.json', dict(status='gpu_wait_timeout', gpu=raw_gpu))
            raise RuntimeError('no free GPU; no model loaded; preserve this directory')
        time.sleep(30)
    gpu, gpu_uuid = available[0]
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_uuid
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    import torch
    from .model import HFPolicy
    torch.manual_seed(CONFIG['seed'])
    model = protocol['model']
    if json.loads((Path(model)/'.spatialframe-download.json').read_text()) != protocol['model_download']:
        raise ValueError('model manifest changed')
    config = dict(protocol=protocol, protocol_sha256=verified['protocol_sha256'], run_id=run_id,
                  provenance=snapshot(output, model), gpu_before_load=raw_gpu, gpu_index=gpu, gpu_uuid=gpu_uuid,
                  git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write_json(output/'config.json', config)
    write_json(output/'status.json', dict(status='loading', gpu_uuid=gpu_uuid))
    try:
        policy = HFPolicy(model, max_new_tokens=CONFIG['max_new_tokens'], max_pixels=CONFIG['max_pixels'])
        rows = read_jsonl(DATA)
        inputs = json.loads((ROOT/'inputs.json').read_text())['samples']
        for split in ('smoke', 'dev'):
            selected = select(rows, split)
            for group, spec in GROUPS.items():
                file = output/f'{split}_{group}.jsonl'
                failures = []
                with file.open('x') as handle:
                    for i, row in enumerate(selected):
                        sid = row['sample_id']
                        image_spec = inputs[sid]['images'][spec['image']]
                        record = dict(sample_id=sid, group=group, model_input=model_input(row,spec['text']),
                                      prompt_sha256=inputs[sid]['groups'][group]['prompt_sha256'],
                                      image_sha256=image_spec['sha256'])
                        torch.cuda.reset_peak_memory_stats()
                        tick = time.perf_counter()
                        try:
                            result = policy.generate([image_spec['path']], prompt(row, group))
                            answer, reason = parse(result['text'])
                            record.update(raw=result, semantic_answer=answer, reason=reason)
                        except Exception as exc:
                            record.update(raw=dict(elapsed_seconds=time.perf_counter()-tick,
                                                   peak_gpu_bytes=torch.cuda.max_memory_allocated()),
                                          semantic_answer=None, reason=f'inference_failure: {type(exc).__name__}: {exc}')
                        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                        handle.flush()
                        write_json(output/'status.json', dict(status='running', split=split, group=group, records=i+1, gpu_uuid=gpu_uuid))
                        if record['reason']:
                            failures.append(record['reason'])
                        if (record['reason'] or '').startswith('inference_failure: OutOfMemoryError'):
                            raise RuntimeError('OOM; preserve partial run, do not resume')
                print('COMPLETE', split, group, len(selected), 'failures', len(failures), flush=True)
                if split == 'smoke' and failures:
                    raise RuntimeError('smoke format/inference failure; dev not started')
        write_json(output/'status.json', dict(status='complete', smoke_records=36, dev_records=576))
        write_json(ROOT/'execution.json', dict(path=str(output), status='complete', config_sha256=sha256(output/'config.json'),
                                             protocol_sha256=verified['protocol_sha256']))
        print('FINISHED', output, flush=True)
    except Exception as exc:
        previous = json.loads((output/'status.json').read_text())
        write_json(output/'status.json', dict(status='failed', error=repr(exc), last_state=previous))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'verify', 'run', 'rebuild-views'])
    parser.add_argument('--model', default='/root/nas/model/Qwen3.5-4B')
    parser.add_argument('--wait-seconds', type=int, default=21600)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare(args.model), indent=2))
    elif args.action == 'verify':
        print(json.dumps(verify(), indent=2))
    elif args.action == 'rebuild-views':
        print(json.dumps(rebuild_views(), indent=2))
    else:
        run(args.wait_seconds)


if __name__ == '__main__':
    main()
