"""Freeze a stratified public dev sample and time physical single-GPU routing.

Use prepare RUN on CPU, then measure RUN on one allocated RTX 3090. Keep model
weights warm. Recompute every image, score, route and evidence view per trial.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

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
    from v2_r4_train_and_eval import public
    rows, asset = public('dev')
    require(len(rows) == 556, 'dev population')
    fields = ('id','image','image_sha256','question','options','category','part','source_group')
    return [{k:r[k] for k in fields} for r in rows], asset['public']


def prepare(run):
    rows, sha = population()
    run.mkdir(parents=True, exist_ok=False)
    write(run/'sample.json', dict(sample(rows), public_sha256=sha))


class Runtime:
    def __init__(self):
        from mirrorframe.local_selector_v2 import Selector
        from v2_r2_collect import MODELS, load_stack
        self.stack = load_stack()
        self.stack[2].model.to('cpu')
        self.reader = Selector(MODELS/'Qwen3.5-4B')
        self.model = None
        require([self.reader.proc.tokenizer.encode(x, add_special_tokens=False) for x in 'ABCD']
                == [[32],[33],[34],[35]], '4B letter token axis')
        self.cut = load(R2/'calibration.json', upstream('v2_r2_local_stack')['calibration.json'])['sizes']['4B']['final']

    def bind(self, seed):
        import torch
        from v2_r2_forward import load_adapter
        from v2_r3_train import restore_fp32
        from v2_r4_train_and_eval import Policy
        self.seed = seed
        self.model,_ = load_adapter(self.reader, '4B', seed, self.model)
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

    def trial(self, row, arm):
        import torch
        from mirrorframe.local_selector_v2 import choose, view
        from paper_p2_forward import measure
        from v2_r2_calibrate import option
        from v2_r3_train import encode, messages
        from v2_r4_train_and_eval import cyclic, features, infer, pre_features, tensors, winner
        opts = list(map(semantic, row['options']))
        frame = parse_reference_frame(row['question'], row['options'])
        self.model.set_adapter(self.seed)
        proc = self.reader.proc
        with Image.open(row['image']) as src:
            image = src.convert('RGB')
        raw = measure(self.model, proc, [image], row, None)['logits']
        direct = cyclic(raw)
        pred = int(winner(direct.mean(0), opts))
        if arm == ARMS[0]:
            return pred, False
        if arm in self.policies:
            policy, cut = self.policies[arm]
            pre = torch.tensor([pre_features(direct, opts, row['question'])], dtype=torch.float32)
            if policy.route(pre).sigmoid().item() < cut:
                return pred, False
        # Stage 9B and 4B sequentially on the same 24 GiB device. Transfers
        # are part of the measured call. Detector and pose stay resident.
        self.model.to('cpu')
        torch.cuda.empty_cache()
        self.stack[2].model.to('cuda')
        key = row['id']
        obs = observe([row], self.stack)[key]
        self.stack[2].model.to('cpu')
        torch.cuda.empty_cache()
        self.model.to('cuda')
        selected = choose(obs['scores'], self.cut['accept'], self.cut['gap'])
        vote, marked = None, raw
        if selected is not None:
            c = obs['candidates'][selected]
            vote = option(row, c)
            crop = view(image, obs['owners'][c['owner_index']]['box'], c['box'])
            marked = measure(self.model, proc, [crop], row, None)['logits']
        if arm == ARMS[1]:
            return pred if vote is None else vote, True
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
        _, post = infer(policy, tensors([record]))
        return record['order'][int(post[0])], True


def summarize(records, ids, gold):
    axes = Counter((r['arm'], r['seed'], r['id']) for r in records)
    require(axes == Counter((a,s,i) for a in ARMS for s in SEEDS for i in ids)
            and len(set(ids)) == 100, 'incomplete latency trials')
    metrics = {}
    for arm in ARMS:
        rows = [r for r in records if r['arm'] == arm]
        seconds = np.array([r['seconds'] for r in rows])
        require(np.isfinite(seconds).all() and (seconds > 0).all(), 'invalid duration')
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
    require(torch.cuda.device_count()==1 and '3090' in torch.cuda.get_device_name(), 'one RTX 3090 required')
    rows, sha = population()
    manifest = load(run/'sample.json')
    require(manifest == dict(sample(rows), public_sha256=sha), 'sample changed')
    bank = {r['id']:r for r in rows}
    for uid in manifest['ids']:
        checked(Path(bank[uid]['image']), bank[uid]['image_sha256'])
    import socket
    import subprocess
    write(run/'protocol.json',dict(host=socket.gethostname(), source_commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(), worker_sha256=digest(Path(__file__)),
        upstream={stage:digest(ROOT/'reports'/stage/'seal.json') for stage in
                  ('v2_r2_local_stack','v2_r3_evidence_sft','v2_r4_frameguard_rl')},
        r5_metrics_sha256=recount['metrics_sha256'], gpu=torch.cuda.get_device_name(),
        sample_sha256=digest(run/'sample.json'),seeds=SEEDS, arms=ARMS, cache='no observation or logits reused',
        timing='resident locator and pose; 4B/9B transfers included; per-trial synchronized wall time'))
    records = []
    with (run/'trials.jsonl').open('x') as out, torch.inference_mode():
        runtime = Runtime()
        for seed in SEEDS:
            runtime.bind(seed)
            for i,uid in enumerate(manifest['ids']):
                for offset in range(len(ARMS)):
                    arm = ARMS[(i+offset)%len(ARMS)]
                    torch.cuda.synchronize()
                    start = perf_counter()
                    pred, call = runtime.trial(bank[uid], arm)
                    torch.cuda.synchronize()
                    r = dict(arm=arm, seed=seed, id=uid, prediction=pred, call=call, seconds=perf_counter()-start)
                    out.write(json.dumps(r)+'\n')
                    out.flush()
                    records.append(r)
    write(run/'blind_seal.json', {n:digest(run/n) for n in ('protocol.json','sample.json','trials.jsonl')})
    write(run/'latency_metrics.json', dict(gpu=torch.cuda.get_device_name(), arms=summarize(records, manifest['ids'], labels('dev'))))
    write(run/'seal.json', {n:digest(run/n) for n in ('blind_seal.json','latency_metrics.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare','measure'))
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    (prepare if args.command == 'prepare' else measure_run)(args.run)
