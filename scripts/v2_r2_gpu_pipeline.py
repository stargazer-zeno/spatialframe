"""Run the offline R2 smoke, observations, training calibration and blind forwards.

Usage: v2_r2_gpu_pipeline.py RUN [--smoke]. A single visible GPU is required.
The smoke-only invocation stops after two train rows. Reuse a bound RUN to
continue observation prefixes. Completed forwards are verified before reuse.
"""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import torch

from mirrorframe.local_selector_v2 import Selector
from v2_r2_calibrate import calibrate, SEEDS
from v2_r2_collect import ROOT, MODELS, FROZEN, collect, load_stack, read, checked, sha, save
from v2_r2_forward import originals, load_adapter, collect as forward

SPLITS = ('train','dev','test')


def bind(run):
    here = Path(__file__).resolve().parents[1]
    source = here.parent/'source.json'
    paths = [ROOT/'reports/v2_r2_local_stack/protocol.json', ROOT/'reports/v2_r0_readiness/seal.json',
             MODELS/'rtmw_pose_manifest.json', MODELS/'ap10k_animal_pose/download_manifest.json']
    hashes = {str(p):sha(p) for p in paths}
    code = read(source)['sha256'] if source.is_file() else {
        str(p.relative_to(here)):sha(p) for d in ('scripts','src') for p in (here/d).rglob('*.py')}
    identity = dict(inputs=hashes,code=code,device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    record = run/'identity.json'
    if record.exists():
        if read(record)!=identity:
            raise ValueError('Run identity changed')
    else:
        if any(run.iterdir()):
            raise ValueError('Existing output has no run identity')
        save(record,identity)


def pipeline(run,smoke=False):
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expected one allocated CUDA device')
    run.mkdir(parents=True,exist_ok=True)
    bind(run)
    start = perf_counter()
    stack = load_stack()
    collect(run/'probe','train',2,stack)
    observations = [json.loads(line) for line in
                    (run/'probe/train/observations.jsonl').read_bytes().splitlines()]
    if len(observations)!=2 or not any(row['scores'] for row in observations):
        raise ValueError('Smoke did not exercise the selector')
    if not (run/'smoke.json').exists():
        save(run/'smoke.json',dict(rows=2,seconds=perf_counter()-start,
             peak_allocated=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),
             row_seconds=[r['observation_seconds'] for r in observations]))
    if smoke:
        return
    for split in SPLITS:
        collect(run,split,stack=stack)
    del stack
    gc.collect()
    torch.cuda.empty_cache()
    items = read(FROZEN/'train.json')
    banks = {size:{s:originals(size,s,'train',items) for s in SEEDS} for size in ('4B','9B')}
    if not (run/'calibration.json').exists():
        calibrate(run,banks)
    for size in banks:
        local = Selector(MODELS/('Qwen3.5-'+size))
        model = None
        for seed in SEEDS:
            model,digest = load_adapter(local,size,seed,model)
            for split in SPLITS:
                folder = run/'blind'/size/seed/split
                manifest = folder/'manifest.json'
                if manifest.exists():
                    checked(folder/'rows.jsonl',read(manifest)['sha256'])
                    continue
                if folder.exists():
                    # Keep an incomplete forward and start this seed/split afresh.
                    from time import time_ns
                    folder.rename(folder.with_name(split+'.partial.'+str(time_ns())))
                forward(run,size,seed,split,(model,local.proc,digest),banks[size][seed] if split=='train' else None)
                print('completed',size,seed,split,flush=True)
        del model,local
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    pipeline(args.run,args.smoke)
