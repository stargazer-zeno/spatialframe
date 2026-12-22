"""Execute the SymPL author's public example or all 1,039 reconstructed queries.

Usage: demo ROOT OUT or benchmark ROOT OUT --scope S3A_RUN. Demo is one CPU
integration test. Benchmark requires a single GPU from gpuq. Model input is
limited to image contents and question. Never load labels in this process.
"""
import argparse
import ast
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image
import torch

from v4_s3_assets import SOURCES, sha
from v4_s3_population import ASSETS, checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3b_runtime import archive, sources, validate, build, DINO_PIN, SNAPSHOT


def example(root):
    with archive(root, 'SymPL') as z:
        prefix = 'SymPL-'+SOURCES['SymPL'][1]+'/'
        tree = ast.parse(z.read(prefix+'run_sympl.py'))
        prompt, = [ast.literal_eval(n.value) for n in ast.walk(tree)
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id == 'prompt']
        return z.read(prefix+'demo/image1.jpg'), prompt


def records(root, scope):
    if scope is None:
        pixels, question = example(root)
        yield 'author_demo', pixels, question
        return
    index, prompts = (inputs(scope, n) for n in ('index.json', 'sympl_prompts.json'))
    if len(prompts) != 1039 or set(prompts) != {i for i, d in index.items() if d['sympl']}:
        raise ValueError('wrong real-image subset')
    for uid, question in sorted(prompts.items()):
        asset, = index[uid]['assets']
        yield uid, checked(ASSETS/asset['image'], asset['image_sha256']), question


def plain(x):
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(str(type(x)))


class Trace:
    """Observe the author's calls. Captured values do not feed back into inference."""
    def __init__(self, pipeline, env):
        self.pipeline = pipeline
        self.data = {}
        generate = pipeline.vlm_model.process_messages

        def logged(messages, **kwargs):
            text = [x['text'] for m in messages for x in m['content'] if x['type'] == 'text']
            images = [x['image'] for m in messages for x in m['content'] if x['type'] == 'image']
            start = time.perf_counter()
            answer = generate(messages, **kwargs)
            entry = dict(prompt_sha256=sha256(json.dumps(text).encode()).hexdigest(),
                         images=[dict(size=i.size, rgb=sha256(i.tobytes()).hexdigest()) for i in images],
                         answer=answer, seconds=time.perf_counter()-start)
            self.data['calls'].append(entry)
            print('VLM call', len(self.data['calls']), round(entry['seconds'], 2), flush=True)
            return answer

        pipeline.vlm_model.process_messages = logged
        estimate = env['estimate_scene_geometry']
        refine = pipeline.detection_module.run_detection_refinement
        project = env['do_projection_2d']
        layout = env['symbolic_layout_prompting']

        def capture_scene(**kwargs):
            self.data.update(names=list(kwargs['objects_of_interest']), viewer=kwargs['ref_viewer'])
            scene = estimate(**kwargs)
            if scene is not None:
                self.data['scene'] = json.loads(json.dumps(scene, default=plain))
            return scene

        def capture_refinement(*args, **kwargs):
            result = refine(*args, **kwargs)
            self.data['boxes'].append(dict(name=args[2], count=len(kwargs['boxes_output']),
                                           selected=result[0]))
            return result

        def capture_projection(**kwargs):
            self.data['category'] = kwargs['category']
            return project(**kwargs)

        def capture_layout(**kwargs):
            self.data['colors'] = dict(kwargs['obj_color_dict'])
            self.canvas = kwargs['simple_img'].copy()
            # Author prints the entire prompt and response. The trace already
            # records both the prompt digest and the original model response.
            with redirect_stdout(io.StringIO()):
                return layout(**kwargs)

        env['estimate_scene_geometry'] = capture_scene
        pipeline.detection_module.run_detection_refinement = capture_refinement
        env['do_projection_2d'] = capture_projection
        env['symbolic_layout_prompting'] = capture_layout

    def predict(self, image, question):
        self.data = dict(calls=[], boxes=[])
        self.canvas = None
        device = self.pipeline.device_vlm
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            answer, _ = self.pipeline.run_sympl(
                image, question, reasoning_category=None, trace_save_dir='',
                visualize_trace=False, return_conv_history=False)
            self.data['answer'] = answer
        except (IndexError, ValueError, TypeError, ZeroDivisionError) as exc:
            # Malformed model outputs count as failures. Never retry with labels.
            self.data.update(answer=None, exception=type(exc).__name__, message=str(exc)[:200])
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        self.data['seconds'] = time.perf_counter()-start
        return json.loads(json.dumps(self.data, default=plain, allow_nan=False))


def run(root, dest, scope):
    if scope is not None and (not os.getenv('GPUQ_JOB_ID') or not os.getenv('CUDA_VISIBLE_DEVICES')
                              or torch.cuda.device_count() != 1):
        raise RuntimeError('benchmark requires one gpuq GPU')
    device = 'cpu' if scope is None else 'cuda:0'
    dest.mkdir(parents=True)
    torch.manual_seed(20261222)
    np.random.seed(20261222)
    start = time.perf_counter()
    validate(root)
    with sources(root) as tmp:
        pipeline, env = build(root, tmp, device)
        trace = Trace(pipeline, env)
        init = time.perf_counter()-start
        count = 0
        with torch.no_grad(), (dest/'traces.jsonl').open('x') as out:
            for uid, pixels, question in records(root, scope):
                with Image.open(io.BytesIO(pixels)) as f:
                    image = f.convert('RGB')
                result = trace.predict(image, question)
                result.update(uid=uid, image=sha256(pixels).hexdigest(),
                              prompt=sha256(question.encode()).hexdigest())
                print(json.dumps(result, sort_keys=True, allow_nan=False), file=out, flush=True)
                count += 1
                if scope is None:
                    if trace.canvas is not None:
                        trace.canvas.save(dest/'layout.png')
                    print('example result', result.get('answer'), result.get('message'), flush=True)
                    if not result.get('colors') or result.get('answer') not in ('Left', 'Right'):
                        raise ValueError('demo did not finish the six stages')
    if count != (1 if scope is None else 1039):
        raise ValueError('incomplete population')
    import transformers
    receipt = dict(n=count, device=device, host=platform.node(), gpuq=os.getenv('GPUQ_JOB_ID'),
                   scope=SCOPE_SHA if scope else None, qwen=SNAPSHOT, dinov2=DINO_PIN,
                   seconds_init=init, python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, numpy=np.__version__,
                   files={p.name: sha(p) for p in sorted(dest.iterdir()) if p.is_file()},
                   code={name: sha(Path(__file__).with_name(name)) for name in
                         ('v4_s3b_run.py', 'v4_s3b_runtime.py')})
    print(write(dest/'seal.json', receipt))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=['demo', 'benchmark'])
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--scope', type=Path)
    args = cli.parse_args()
    if (args.mode == 'benchmark') != bool(args.scope):
        cli.error('supply --scope exactly in benchmark mode')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD='1', MPLBACKEND='Agg')
    run(args.root, args.out, args.scope)
