"""Freeze a stratified public dev sample and time physical single-GPU routing.

Use prepare RUN on CPU, then measure RUN on one allocated 24 GiB-class GPU. Keep model
weights warm. Recompute every image, score, route and evidence view per trial.
"""
import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
import subprocess
import random
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from PIL import Image

from mirrorframe.frame_geometry_v2 import parse_reference_frame
from v2_r5_collect_and_forward import (ROOT, R2, R3, R4, SEEDS, checked, digest,
    frame_aligned_observation, load, local_view, observe, require, semantic, upstream, write)

SAMPLE_SEED = 20260920
ARMS = ('SFT-Cyclic', 'FrameGuard-Local-R2', 'RL-High', 'RL-Balanced')


def sample(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[parse_reference_frame(r['question'], r['options']), r['category']].append(r['id'])
    n = len(rows)
    require(n >= 100 and len({r['id'] for r in rows}) == n, 'invalid dev population')
    rng = random.Random(SAMPLE_SEED)
    quotas = {k: 100*len(v)//n for k,v in groups.items()}
    order = sorted(groups, key=lambda k: (-(100*len(groups[k]) % n), k))
    for k in order[:100-sum(quotas.values())]:
        quotas[k] += 1
    ids = [uid for k in sorted(groups) for uid in rng.sample(sorted(groups[k]), quotas[k])]
    rng.shuffle(ids)
    return dict(seed=SAMPLE_SEED, ids=ids, strata={'/'.join(k): quotas[k] for k in sorted(groups)},
                ids_sha256=hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest())


def population():
    from v2_r2_collect import FROZEN
    asset = load(ROOT/'reports/paper_p4_scale_9b/audit.json')['public_assets']['dev']
    rows = load(FROZEN/'dev.json', asset['public'])
    require(len(rows) == 556, 'dev population')
    fields = ('id','image','image_sha256','question','options','category','part','source_group')
    return [{k:r[k] for k in fields} for r in rows], asset['public']


def prepare(run):
    rows, sha = population()
    run.mkdir(parents=True, exist_ok=False)
    write(run/'sample.json', dict(sample(rows), public_sha256=sha))


class Runtime:
    def __init__(self, seed):
        from mirrorframe.local_selector_v2 import Selector
        from v2_r2_collect import MODELS
        import torch
        from v2_r2_forward import load_adapter
        from v2_r3_train import restore_fp32
        from v2_r4_train_and_eval import Policy
        self.reader = Selector(MODELS/'Qwen3.5-4B')
        require([self.reader.proc.tokenizer.encode(x, add_special_tokens=False) for x in 'ABCD']
                == [[32],[33],[34],[35]], '4B letter token axis')
        self.cut = load(R2/'calibration.json', upstream('v2_r2_local_stack')['calibration.json'])['sizes']['4B']['final']
        self.seed = seed
        self.model,_ = load_adapter(self.reader, '4B', seed)
        audit = load(R3/'training_audit.json', upstream('v2_r3_evidence_sft')['training_audit.json'])[seed]
        folder = R3/seed/seed
        checked(folder/'adapter_model.safetensors', audit['weights'])
        checked(folder/'adapter_config.json', audit['config'])
        self.model.load_adapter(folder, adapter_name='dual'+seed, is_trainable=False)
        restore_fp32(self.model, 'dual'+seed, folder)
        self.model.eval()
        fits = upstream('v2_r4_frameguard_rl')['fits']
        name = f'oof_local_{seed}.json'
        picks = load(R4/name, fits[name])['picks']
        self.policies = {}
        for arm in ARMS[2:]:
            point = picks[arm]
            name = f"local_{seed}_RL_{point['cost']}.pt"
            weights = torch.load(checked(R4/name, fits[name]), map_location='cpu', weights_only=True)
            policy = Policy(weights['route.0.weight'].shape[1], weights['answer.0.weight'].shape[1])
            policy.load_state_dict(weights)
            self.policies[arm] = policy.eval(), point['cut']

    def pre(self, row, arm):
        import torch
        from paper_p2_forward import measure
        from v2_r4_train_and_eval import cyclic, pre_features, winner
        opts = list(map(semantic, row['options']))
        self.model.set_adapter(self.seed)
        proc = self.reader.proc
        with Image.open(row['image']) as src:
            image = src.convert('RGB')
        raw = measure(self.model, proc, [image], row, None)['logits']
        direct = cyclic(raw)
        pred = int(winner(direct.mean(0), opts))
        call = arm == ARMS[1]
        if arm in self.policies:
            policy, cut = self.policies[arm]
            pre = torch.tensor([pre_features(direct, opts, row['question'])], dtype=torch.float32)
            call = policy.route(pre).sigmoid().item() >= cut
        return raw, pred, call

    def post(self, row, arm, raw, pred, obs):
        from mirrorframe.local_selector_v2 import choose, view
        from paper_p2_forward import measure
        from v2_r2_calibrate import option
        from v2_r3_train import encode, messages
        from v2_r4_train_and_eval import features, infer, tensors
        key = row['id']
        opts = list(map(semantic, row['options']))
        frame = parse_reference_frame(row['question'], row['options'])
        self.model.set_adapter(self.seed)
        proc = self.reader.proc
        with Image.open(row['image']) as src:
            image = src.convert('RGB')
        selected = choose(obs['scores'], self.cut['accept'], self.cut['gap'])
        vote, marked = None, raw
        if selected is not None:
            c = obs['candidates'][selected]
            vote = option(row, c)
            crop = view(image, obs['owners'][c['owner_index']]['box'], c['box'])
            marked = measure(self.model, proc, [crop], row, None)['logits']
        if arm == ARMS[1]:
            return pred if vote is None else vote
        obs = frame_aligned_observation(row, obs, image.size)
        item = dict(row, options=opts, frame=frame)
        evidence,_ = local_view(item, obs, self.cut, image.size)
        self.model.set_adapter('dual'+self.seed)
        batch = encode(proc, messages(item, evidence, range(len(opts))), self.model.device)
        logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:,-1,32:32+len(opts)].float().tolist()
        dual = dict(id=key, options=opts, group=row['source_group'], applied={'local/clean': True},
                    scores={'local/clean': logits})
        record = features((row, dict(id=key, values=[dict(direct=z) for z in raw]), dual,
                           dict(id=key, logits=marked, vote=vote), obs, dict(id=key, frame=frame),
                           dict(id=key), None), 'local', 'clean')
        _, post = infer(self.policies[arm][0], tensors([record]))
        return int(record['order'][int(post[0])])


def timed(fn, *args):
    import torch
    torch.cuda.synchronize()
    start = perf_counter()
    value = fn(*args)
    torch.cuda.synchronize()
    return value, perf_counter() - start


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def gpu_contended():
    # gpuq exposes exactly one device by UUID. Query its compute PIDs on the
    # host axis, which can differ from the PID namespace used by the worker.
    device = os.environ.get('CUDA_VISIBLE_DEVICES') or '0'
    output = subprocess.check_output(['nvidia-smi', '-i', device, '--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'], text=True)
    return len(set(output.split())) > 1


def load_resident(factory, *args):
    """Wait out competing allocations before starting a resident timed phase."""
    import torch
    # Establish this process's CUDA context before counting compute PIDs.
    context_marker = torch.empty(1, device='cuda')
    while True:
        if gpu_contended():
            print('Waiting for the allocated GPU before loading', flush=True)
            sleep(30)
            continue
        try:
            model = factory(*args)
        except torch.OutOfMemoryError:
            if not gpu_contended():
                raise
        else:
            if not gpu_contended():
                return model
            del model
        # Outside the exception scope, release all partially loaded weights.
        release()
        print('Concurrent GPU allocation during initialization; retrying before timing', flush=True)


def group_trials(rows, seed, arm):
    from v2_r2_collect import load_stack
    runtime = load_resident(Runtime, seed)
    records, called = [], []
    for row in rows:
        (raw, pred, call), seconds = timed(runtime.pre, row, arm)
        record = dict(id=row['id'], seed=seed, arm=arm, prediction=pred, call=call,
                      pre_seconds=seconds, obs_seconds=0., post_seconds=0.)
        records.append(record)
        if call:
            called.append((row, raw, record))
    del runtime
    release()
    if called:
        stack = load_resident(load_stack)
        observations = {}
        for row, _, record in called:
            obs, record['obs_seconds'] = timed(observe, [row], stack)
            observations.update(obs)
        del stack
        release()
        runtime = load_resident(Runtime, seed)
        for row, raw, record in called:
            record['prediction'], record['post_seconds'] = timed(
                runtime.post, row, arm, raw, record['prediction'], observations[row['id']])
        del runtime
        release()
    for record in records:
        record['seconds'] = sum(record[k] for k in ('pre_seconds','obs_seconds','post_seconds'))
    return records


def supported_gpu(count, name, memory_bytes):
    return count == 1 and ('3090' in name or '4090' in name or memory_bytes >= 22 * 2**30)


def summarize(records, ids, gold):
    axes = Counter((r['arm'], r['seed'], r['id']) for r in records)
    require(axes == Counter((a,s,i) for a in ARMS for s in SEEDS for i in ids)
            and len(set(ids)) == 100, 'incomplete latency trials')
    metrics = {}
    for arm in ARMS:
        rows = [r for r in records if r['arm'] == arm]
        seconds = np.array([r['seconds'] for r in rows])
        require(np.isfinite(seconds).all() and (seconds > 0).all(), 'invalid duration')
        for r in rows:
            pre, obs, post = (r[k] for k in ('pre_seconds','obs_seconds','post_seconds'))
            require(pre > 0 and (obs > 0 and post > 0 if r['call'] else obs == post == 0.)
                    and r['seconds'] == pre + obs + post, 'invalid phase durations')
        calls = sum(r['call'] for r in rows)
        require(all(type(r['call']) is bool for r in rows) and
                (arm != ARMS[0] or calls == 0) and (arm != ARMS[1] or calls == 300), 'invalid calls')
        metrics[arm] = dict(trials=len(rows), mean=float(seconds.mean()), p50=float(np.median(seconds)),
                            p90=float(np.percentile(seconds,90)), p95=float(np.percentile(seconds,95)),
                            calls=calls, accuracy=sum(r['prediction']==gold[r['id']] for r in rows)/len(rows))
    for values in metrics.values():
        values['wall_clock_speedup'] = metrics[ARMS[1]]['mean']/values['mean']
    return metrics


def measure_run(run):
    import torch
    from v2_r4_recount import labels
    folder = ROOT/'reports/v2_r5_blind_consensus'
    recount = load(folder/'independent_recount.json')
    require(recount['verified'] is True, 'R5 recount required')
    checked(folder/'metrics.json', recount['metrics_sha256'])
    count = torch.cuda.device_count()
    require(count == 1, 'one allocated GPU required')
    gpu = torch.cuda.get_device_properties(0)
    require(supported_gpu(count, gpu.name, gpu.total_memory), 'unsupported GPU')
    hardware = dict(gpu=gpu.name, device_count=count, memory_bytes=gpu.total_memory)
    rows, sha = population()
    manifest = load(run/'sample.json')
    require(manifest == dict(sample(rows), public_sha256=sha), 'sample changed')
    bank = {r['id']:r for r in rows}
    for uid in manifest['ids']:
        checked(Path(bank[uid]['image']), bank[uid]['image_sha256'])
    import socket
    write(run/'protocol.json',dict(host=socket.gethostname(), source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(), worker_sha256=digest(Path(__file__)),
        upstream={stage:digest(ROOT/'reports'/stage/'seal.json') for stage in
                  ('v2_r2_local_stack','v2_r3_evidence_sft','v2_r4_frameguard_rl')},
        r5_metrics_sha256=recount['metrics_sha256'], **hardware,
        sample_sha256=digest(run/'sample.json'),seeds=SEEDS, arms=ARMS, cache='no observation or logits reused',
        queue_job=os.environ.get('GPUQ_JOB_ID'), visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'),
        initialization='wait for sole compute process; discard contested loads outside trial timing',
        timing='three resident phases; synchronized per-trial wall time excludes model loading'))
    records = []
    with (run/'trials.jsonl').open('x') as out, torch.inference_mode():
        selected = [bank[uid] for uid in manifest['ids']]
        for seed in SEEDS:
            for arm in ARMS:
                group = group_trials(selected, seed, arm)
                out.writelines(json.dumps(r)+'\n' for r in group)
                out.flush()
                records.extend(group)
                print(seed, arm, len(group), flush=True)
    write(run/'blind_seal.json', {n:digest(run/n) for n in ('protocol.json','sample.json','trials.jsonl')})
    write(run/'latency_metrics.json', dict(**hardware, arms=summarize(records, manifest['ids'], labels('dev'))))
    write(run/'seal.json', {n:digest(run/n) for n in ('blind_seal.json','latency_metrics.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare','measure'))
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    (prepare if args.command == 'prepare' else measure_run)(args.run)
