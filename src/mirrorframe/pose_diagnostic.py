"""Controlled pose-density, connectivity, identity and numeric-fusion diagnostic.

Usage: python -m mirrorframe.pose_diagnostic prepare|verify|run|rebuild-views.
Reads accepted assisted pairs and original images; writes versioned frozen
inputs, deterministic overlays and independent raw predictions. Reviewed side
identities are oracle diagnostics, never advertised as automatic tool outputs.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import uuid

from PIL import Image, ImageDraw, ImageFont
from .io import read_jsonl, safe_image, sha256, write_json
from .paired_diagnostic import DATA, IMAGES, CONFIG, parse, select, anchors
from .paired_diagnostic import model_input as baseline_input
from .overlay_diagnostic import prompt as baseline_prompt, render as baseline_render, free_gpus
from .provenance import snapshot

ROOT = Path('artifacts/pose_diagnostic_v1')
VIEWS = Path('artifacts/tool_views/pose_diagnostic_v1')
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
JOINTS = ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')
CODES = dict(zip(JOINTS, ('S', 'E', 'W', 'H', 'K', 'A')))
EDGES = (('shoulder', 'elbow'), ('elbow', 'wrist'), ('shoulder', 'hip'),
         ('hip', 'knee'), ('knee', 'ankle'))
GROUPS = {
    'A': dict(image='A', numeric=False, label='原图／原提示'),
    'VD': dict(image='VD', numeric=False, label='原VD：框＋两个匿名点／原图例'),
    'C': dict(image='VD', numeric=False, label='框＋两个匿名点／新统一图例'),
    'P': dict(image='P', numeric=False, label='相关上肢或下肢全部点'),
    'S': dict(image='S', numeric=False, label='相关肢体全部点＋连线'),
    'F': dict(image='F', numeric=False, label='全身全部可用点'),
    'G': dict(image='G', numeric=False, label='全身全部可用点＋骨架'),
    'N': dict(image='A', numeric=True, label='原图＋全身匿名骨架坐标'),
    'GN': dict(image='G', numeric=True, label='全身匿名骨架图＋同信息坐标'),
    'I': dict(image='I', numeric=False, label='全身骨架＋审核左右身份（oracle）'),
    'IN': dict(image='I', numeric=True, label='左右身份骨架图＋同信息坐标（oracle）'),
}
COMPARISONS = [('A', 'VD'), ('VD', 'C'), ('C', 'P'), ('P', 'S'), ('P', 'F'),
               ('S', 'G'), ('F', 'G'), ('G', 'GN'), ('N', 'GN'), ('G', 'I'), ('I', 'IN')]
COMPARISONS += [('VD', g) for g in ('P', 'S', 'F', 'G', 'N', 'GN', 'I', 'IN')]
SCHEMA = (
    "Answer the current question using the image and supplied observations. "
    "Body side means the subject's own anatomical side, not the viewer's side; "
    "image side means left or right in the displayed image. "
    "Coordinates are original-image pixels with top-left origin, x rightward, y downward. "
    "Boxes are [x_min,y_min,x_max,y_max]. Red outline/target_box marks the queried part; "
    "blue outline/subject_box marks its owner. Yellow dots are shoulder or hip joints; "
    "green dots are other joints. S=shoulder, E=elbow, W=wrist, H=hip, K=knee, A=ankle. "
    "Lines join observed joints of the same body; missing joints are omitted, not guessed. "
    "Without L-/R- prefixes, joint marks and list order do not identify anatomical left/right. "
    "If present, L-/R- prefixes or anatomical_side explicitly identify the SUBJECT's anatomical "
    "left/right. They are supplied pose identities, not image-left/image-right. "
    "Numeric joints list joint type and position; edges join zero-based indices in that list. "
    "anonymous_anchors are the two shoulders for upper-limb questions or hips for lower-limb questions. "
    "For body-side questions trace the target's limb and its ownership; do not substitute image side. "
    "For image-side questions compare the target center with the midpoint requested in the question. "
    "Return only a JSON object with exactly one field semantic_answer, whose value is left, right, "
    "or unknown. Use unknown if evidence is insufficient. Do not use Markdown, backticks, code fences, "
    "explanations, or thinking text. Your response must start with { and end with }.\n"
)
STYLE = dict(boxes='identical to VD', points='shoulder/hip yellow; others green (80,230,120)',
             edges='white; max(1, round(min(size)/384)); drawn before joints',
             labels='black stroke, white type code; I/IN add anatomical L-/R- prefix',
             font_size='max(12, round(min(size)/40))', font_sha256=None,
             missing='omit; connect only directly adjacent available endpoints',
             anonymous_order='sort by x,y,joint; edges sorted by spatial indices')


def family(row):
    question = row['question']
    target = question.split('属于')[0].rsplit('的', 1)[-1]
    if '双肩' in question or ('属于' in question and '手' in target):
        return JOINTS[:3]
    if '双髋' in question or ('属于' in question and any(s in target for s in ('鞋','脚','腿','靴'))):
        return JOINTS[3:]
    raise ValueError('unknown current-question limb family')


def geometry(row, relevant=False, identity=False):
    allowed = family(row) if relevant else JOINTS
    present = []
    for side in ('left', 'right'):
        for joint in allowed:
            point = row['keypoints'].get(side+'_'+joint)
            if point is not None:
                if len(point) != 2 or not all(isinstance(x, (int,float)) and math.isfinite(x) for x in point):
                    raise ValueError('invalid joint coordinate')
                present.append((list(point), joint, side))
    present.sort(key=lambda p:(p[0][0],p[0][1],p[1]))
    if len({(p[0][0], p[0][1], p[1]) for p in present}) != len(present):
        raise ValueError('ambiguous coincident joints; cannot assign anonymous indices safely')
    lookup = {(s,j): i for i,(_,j,s) in enumerate(present)}
    nodes = [dict(joint=j, position=p, **({'anatomical_side':s} if identity else {})) for p,j,s in present]
    edges = []
    for side in ('left','right'):
        for a,b in EDGES:
            if (side,a) in lookup and (side,b) in lookup:
                edges.append(sorted((lookup[side,a],lookup[side,b])))
    for joint in ('shoulder','hip'):
        if ('left',joint) in lookup and ('right',joint) in lookup:
            edges.append(sorted((lookup['left',joint],lookup['right',joint])))
    return dict(joints=nodes, edges=sorted(edges))


def model_input(row, group):
    observations = {}
    if GROUPS[group]['numeric']:
        observations = baseline_input(row, 'D')['observations']
        observations.update(geometry(row, identity=(group=='IN')))
    return dict(question=row['question'], observations=observations)


def prompt(row, group):
    if group in ('A','VD'):
        return baseline_prompt(row, group)
    return SCHEMA + json.dumps(model_input(row,group),ensure_ascii=False,allow_nan=False)


def render(row, variant, destination):
    original = safe_image(IMAGES,row['image'])
    baseline_render(original, baseline_input(row,'D')['observations'], destination)
    if variant == 'VD':
        return
    pose = geometry(row,relevant=variant in ('P','S'),identity=variant=='I')
    # Recreate boxes only: all available points are then rendered exactly once.
    baseline_render(original,baseline_input(row,'C')['observations'],destination)
    with Image.open(destination) as source:
        im = source.convert('RGB')
    draw = ImageDraw.Draw(im)
    radius = max(3,round(min(im.size)/128))
    font = ImageFont.truetype(str(FONT),max(12,round(min(im.size)/40)))
    if variant in ('S','G','I'):
        for a,b in pose['edges']:
            draw.line([tuple(pose['joints'][a]['position']),tuple(pose['joints'][b]['position'])],
                      fill='white',width=max(1,round(min(im.size)/384)))
    for node in pose['joints']:
        x,y = node['position']
        color = (255,204,0) if node['joint'] in ('shoulder','hip') else (80,230,120)
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=color,outline='black',width=1)
        label = CODES[node['joint']]
        if variant == 'I':
            label = node['anatomical_side'][0].upper()+'-'+label
        bounds = draw.textbbox((0,0),label,font=font,stroke_width=1)
        tx = min(max(0,x+radius+2),max(0,im.width-(bounds[2]-bounds[0])-2))
        ty = min(max(0,y-radius-2),max(0,im.height-(bounds[3]-bounds[1])-4))
        draw.text((tx,ty),label,font=font,fill='white',stroke_width=1,stroke_fill='black')
    im.save(destination,format='PNG')


def source_hashes():
    return {name:sha256(Path(__file__).with_name(name)) for name in
            ('pose_diagnostic.py','overlay_diagnostic.py','paired_diagnostic.py','model.py','io.py','provenance.py')}


def prepare(model):
    if (ROOT/'protocol.json').exists():
        raise FileExistsError('frozen protocol exists')
    ROOT.mkdir(parents=True,exist_ok=True)
    VIEWS.mkdir(parents=True,exist_ok=False)
    rows = read_jsonl(DATA)
    inputs, rendered = {}, {}
    for row in select(rows,'smoke')+select(rows,'dev'):
        original = safe_image(IMAGES,row['image'])
        with Image.open(original) as im:
            width,height=im.size
        pose = geometry(row)
        if any(not (0 <= n['position'][0] <= width and 0 <= n['position'][1] <= height) for n in pose['joints']):
            raise ValueError('pose outside image')
        images = {'A':dict(path=str(original.relative_to(Path.cwd())),sha256=sha256(original))}
        for variant in ('VD','P','S','F','G','I'):
            # Question excluded from file naming to allow paired members to share exact images.
            geometry_key = dict(original=images['A']['sha256'],boxes=baseline_input(row,'D')['observations'],
                pose=geometry(row,relevant=variant in ('P','S'),identity=variant=='I'),variant=variant)
            key=hashlib.sha256(json.dumps(geometry_key,sort_keys=True).encode()).hexdigest()
            if key not in rendered:
                out=VIEWS/(key+'.png')
                render(row,variant,out)
                import numpy as np
                with Image.open(original) as a, Image.open(out) as b:
                    if a.size != b.size: raise ValueError('image resized')
                    changed=float(np.any(np.array(a.convert('RGB'))!=np.array(b),axis=2).mean())
                rendered[key]=dict(path=str(out),sha256=sha256(out),changed_pixel_fraction=changed)
            images[variant]=rendered[key]
        inputs[row['sample_id']]=dict(images=images,joint_count=len(pose['joints']),
            groups={g:dict(prompt_sha256=hashlib.sha256(prompt(row,g).encode()).hexdigest(),image=s['image']) for g,s in GROUPS.items()})
    write_json(ROOT/'inputs.json',dict(samples=inputs,rendered_count=len(rendered),images_in_git=False))
    style=dict(STYLE,font_sha256=sha256(FONT))
    protocol=dict(CONFIG,protocol='pose_diagnostic_v1',groups=GROUPS,comparisons=COMPARISONS,style=style,
        data_sha256=sha256(DATA),input_manifest_sha256=sha256(ROOT/'inputs.json'),source_sha256=source_hashes(),
        model=str(Path(model).resolve()),model_download=json.loads((Path(model)/'.spatialframe-download.json').read_text()),
        frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        selection={s:[r['sample_id'] for r in select(rows,s)] for s in ('smoke','dev')},
        smoke_gate='4 train questions per group; inference failures stop; formatting failures retained and scored wrong, no prompt tuning',
        primary='Report joint best overall and pair accuracy; rank anonymous and reviewed-identity oracle conditions separately; no global optimum claim',
        secondary='body/screen, VD-relative corrections/harms, 2000 source-group bootstrap, unadjusted descriptive comparisons',
        freeze='No input/prompt/style tuning after dev; preserve all raw failures; no resume',
        scope='Previously exposed assisted 32-pair dev; evidence_verified=false; no real automatic pose tool or training',
        backend='One currently free GPU only; wait before loading; no CPU/GPU result mixing',
        output='Strict paired v3 JSON parser. Secondary exact-fence sensitivity only; never change primary outputs.',
        future_agent_idea='Annotation tools as callable observations; learn selection and stopping with real tool trajectories after fixed-input comparisons.')
    write_json(ROOT/'protocol.json',protocol)
    return verify()


def verify():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    if protocol['groups']!=GROUPS or protocol['source_sha256']!=source_hashes():
        raise ValueError('source or groups changed after freeze')
    if protocol['style']!=dict(STYLE,font_sha256=sha256(FONT)):
        raise ValueError('style/font changed')
    if protocol['data_sha256']!=sha256(DATA) or protocol['input_manifest_sha256']!=sha256(ROOT/'inputs.json'):
        raise ValueError('data/inputs changed')
    inputs=json.loads((ROOT/'inputs.json').read_text())['samples']
    rows=read_jsonl(DATA)
    seen=set()
    for split in ('smoke','dev'):
        selected=select(rows,split)
        if [r['sample_id'] for r in selected]!=protocol['selection'][split]: raise ValueError('selection changed')
        for row in selected:
            item=inputs[row['sample_id']]
            for image in item['images'].values():
                if image['path'] not in seen:
                    if sha256(image['path'])!=image['sha256']: raise ValueError('image changed')
                    seen.add(image['path'])
            for group in GROUPS:
                if item['groups'][group]['prompt_sha256']!=hashlib.sha256(prompt(row,group).encode()).hexdigest():
                    raise ValueError('prompt changed')
    return dict(verified=True,samples=len(inputs),distinct_images=len(seen),protocol_sha256=sha256(ROOT/'protocol.json'))


def rebuild_views():
    manifest=json.loads((ROOT/'inputs.json').read_text())['samples']
    VIEWS.mkdir(parents=True,exist_ok=True)
    for row in read_jsonl(DATA):
        if row['sample_id'] not in manifest: continue
        for variant,spec in manifest[row['sample_id']]['images'].items():
            if variant=='A' or Path(spec['path']).exists(): continue
            temporary=Path(spec['path']).with_suffix('.rebuild.png')
            render(row,variant,temporary)
            if sha256(temporary)!=spec['sha256']: raise ValueError('rebuilt image mismatch')
            temporary.rename(spec['path'])
    return verify()


def run(wait_seconds):
    verified = verify()
    protocol = json.loads((ROOT/'protocol.json').read_text())
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + re.sub(r'[^a-zA-Z0-9_-]', '-', socket.gethostname()) + '_pose_' + uuid.uuid4().hex[:8]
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
                        record = dict(sample_id=sid, group=group, model_input=model_input(row,group),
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
                if split == 'smoke' and any(f.startswith('inference_failure:') for f in failures):
                    raise RuntimeError('smoke inference failure; dev not started')
        write_json(output/'status.json', dict(status='complete', smoke_records=4*len(GROUPS), dev_records=64*len(GROUPS)))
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
