"""Build or run four Qwen visual controls on the train-disjoint real SymPL subset.

Usage: prepare RUN ASSET_ROOT, then infer RUN ASSET_ROOT NEW_OUTPUT on one
gpuq GPU. Preparation validates and archives the actual pixels and text without
answers. Inference emits raw replies with model-call timings, never metrics.
These controls reuse fixed detections and are not end-to-end SymPL.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
import torch

from v4_s3_assets import SOURCES, sha
from v4_s3_population import ASSETS, checked, write
from v4_s3_replay import SCOPE_SHA, inputs, parse
from v4_s3_score import verify


MODEL = Path(os.environ.get('SPATIALFRAME_QWEN25', '/root/nas/model/Qwen2.5-VL-7B-Instruct'))
SNAPSHOT = '743fe797a3669504d321814da74cfcdafd5a5e6e6aa1ee8cd358798c2f06c24d'


def upstream(root, module):
    _, rev, pin = SOURCES['SymPL']
    path = f'SymPL-{rev}/sympl/{module}.py'
    namespace = {'__name__': 'sympl_control'}
    with ZipFile(io.BytesIO(checked(root/'repos/SymPL.zip', pin))) as archive:
        exec(compile(archive.read(path), path, 'exec'), namespace)
    return SimpleNamespace(**namespace)


def grid(image):
    """Fixed 4x4 image-coordinate scaffold. Never encoded in viewpoint coordinates."""
    out = image.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out, 'RGBA')
    width = max(1, round(min(w, h)/360))
    for i in range(1, 4):
        draw.line((w*i/4, 0, w*i/4, h), (0, 255, 255, 175), width)
        draw.line((0, h*i/4, w, h*i/4), (0, 255, 255, 175), width)
    return out


def label_position(x, y, side, canvas, occupied):
    """Place a square callout near its anchor, leaving previous labels intact."""
    w, h = canvas
    for radius in range(4):
        for dy in range(-radius, radius+1):
            for dx in range(-radius, radius+1):
                u = max(0, min(x + dx*side, w-side))
                v = max(0, min(y + dy*side, h-side))
                if all(abs(u-a) >= side or abs(v-b) >= side for a, b in occupied):
                    return u, v
    raise ValueError('no room for independent box labels')


def marked(image, entities):
    """Mark in left-to-right image order, independent of role and answer order."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    size = max(12, round(min(out.size)/24))
    font = ImageFont.load_default(size=size)
    legend, labels, anchors = [], [], []
    for j, (name, box) in enumerate(sorted(entities, key=lambda x: (*x[1], x[0])), 1):
        x, y, right, bottom = [round(v) for v in box]
        draw.rectangle((x, y, right, bottom), outline='#00ffff', width=max(2, size//9))
        anchor = (max(0, min(x, out.width-1)), max(0, min(y, out.height-1)))
        anchors.append(anchor)
        labels.append(label_position(anchor[0], anchor[1]-size-3, size+5, out.size, labels))
        legend.append(f'{j} = {name}')
    for (x, y), anchor in zip(labels, anchors):
        draw.line((x+size//2, y+size//2, *anchor), fill='#00ffff', width=2)
    for j, (x, y) in enumerate(labels, 1):
        draw.rectangle((x, y, x+size+3, y+size+3), fill='#00ffff')
        draw.text((x+2, y), str(j), fill='black', font=font)
    return out, 'Numbered boxes mark possible objects. ' + ', '.join(legend) + '. '


def visual_prompt(question):
    category, _ = parse(question)
    instruction = {'left_right': 'Return just left or right.',
                   'visibility': 'Return just visible or not.',
                   'facing': 'Return just the name of one object.'}
    return question + ' ' + instruction[category]


def color_prompt(parser, category):
    name = {'left_right': 'lr_simple_one', 'visibility': 'visibility_simple',
            'facing': 'facing_simple'}[category]
    return parser.get_prompt_by_type(name).format(obj='red', obj_1='red', obj_2='blue')


def encode(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG', compress_level=1)
    return buf.getvalue()


def prepare(run, root):
    from v4_s0_geometry import Inputs
    index, prompts = (inputs(run, n) for n in ('index.json', 'sympl_prompts.json'))
    rows, seal = verify(run, 'reproject', set(prompts))
    data = Inputs()
    parser = upstream(root, 'prompts').PromptParser(None)
    dest = run/'visual_v2'
    dest.mkdir()
    ids = sorted(i for i in prompts if not index[i]['train_overlap'])

    def make(uid):
        asset, = index[uid]['assets']
        with Image.open(io.BytesIO(checked(ASSETS/asset['image'], asset['image_sha256']))) as f:
            image = f.convert('RGB')
        question = prompts[uid]
        prompt = visual_prompt(question)
        entry = {'raw': (prompt, None), 'grid': (prompt, encode(grid(image)))}
        row = rows[uid]
        if not row['failure']:
            category, names = parse(question)
            if names != tuple(row['names']) or category != row['category']:
                raise ValueError('query drift')
            objects = data.geometry(asset)['objects']
            boxes = [(name, objects[j]['box']) for name, j in zip(names, row['ids'], strict=True)]
            img, legend = marked(image, boxes)
            entry['boxes'] = (legend+prompt, encode(img))
            entry['color'] = (color_prompt(parser, category), None)
        return uid, entry

    jobs, counts = {}, Counter()
    with ThreadPoolExecutor(4) as pool, ZipFile(dest/'overlays.zip', 'x') as views:
        for uid, entry in pool.map(make, ids):
            jobs[uid] = {}
            for condition, (prompt, pixels) in entry.items():
                counts[condition] += 1
                jobs[uid][condition] = prompt
                if pixels:
                    views.writestr(uid+'-'+condition+'.png', pixels)
    receipt = dict(scope=SCOPE_SHA, source_layout=seal, n=len(ids), counts=counts,
                   prompts=write(dest/'jobs.json', jobs), images=sha(dest/'overlays.zip'),
                   model=SNAPSHOT, script=sha(Path(__file__)))
    print(write(dest/'seal.json', receipt), counts)


def load_model(root):
    if torch.cuda.device_count() != 1 or not os.getenv('CUDA_VISIBLE_DEVICES') or not os.getenv('GPUQ_JOB_ID'):
        raise RuntimeError('one gpuq GPU required')
    manifest = json.loads(checked(MODEL/'symguard_snapshot.json', SNAPSHOT))
    for name, digest in manifest['files'].items():
        if name.startswith('.') or name.endswith('.md'):
            continue
        if sha(MODEL/name) != digest:
            raise ValueError('model mismatch: '+name)
    os.environ['HF_HUB_OFFLINE'] = '1'
    factory = upstream(root, 'vlms/vlm_qwenvl2_5').ModelQwenVL2_5
    return factory(SimpleNamespace(pretrained_model=str(MODEL)), 'cuda:0')


def infer(run, root, dest):
    folder = run/'visual_v2'
    seal = json.loads((folder/'seal.json').read_bytes())
    if seal['scope'] != SCOPE_SHA or seal['model'] != SNAPSHOT or seal['script'] != sha(Path(__file__)):
        raise ValueError('protocol mismatch')
    jobs = json.loads(checked(folder/'jobs.json', seal['prompts']))
    index = inputs(run, 'index.json')
    if set(jobs) != {i for i, r in index.items() if r['sympl'] and not r['train_overlap']}:
        raise ValueError('population mismatch')
    layouts = run/'reproject/layouts.zip'
    if sha(layouts) != seal['source_layout']['images'] or sha(folder/'overlays.zip') != seal['images']:
        raise ValueError('image drift')
    dest.mkdir(parents=True)
    model = load_model(root)
    counts = Counter()
    with (ZipFile(layouts) as canvases, ZipFile(folder/'overlays.zip') as overlays,
          (dest/'replies.jsonl').open('x') as output, torch.inference_mode()):
        for uid, variants in jobs.items():
            asset, = index[uid]['assets']
            for name, prompt in variants.items():
                if name == 'raw':
                    pixels = checked(ASSETS/asset['image'], asset['image_sha256'])
                elif name == 'color':
                    pixels = canvases.read(uid+'.png')
                else:
                    pixels = overlays.read(uid+'-'+name+'.png')
                with Image.open(io.BytesIO(pixels)) as f:
                    image = f.convert('RGB')
                image.info.clear()
                torch.cuda.synchronize()
                start = time.perf_counter()
                reply = model.generate_response(prompt, image)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                record = dict(uid=uid, condition=name, reply=reply, seconds=elapsed,
                              input_sha256=sha256(pixels).hexdigest())
                print(json.dumps(record), file=output, flush=True)
                counts[name] += 1
    if counts != seal['counts']:
        raise ValueError('incomplete inference')
    print(write(dest/'seal.json', dict(inputs=seal, replies=sha(dest/'replies.jsonl'),
                                      gpuq=os.environ['GPUQ_JOB_ID'], counts=counts)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['prepare', 'infer'])
    cli.add_argument('run', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('dest', type=Path, nargs='?')
    args = cli.parse_args()
    if args.action == 'prepare':
        prepare(args.run, args.root)
    elif args.dest:
        infer(args.run, args.root, args.dest)
    else:
        cli.error('infer requires an unused output directory')
