"""Freeze approved P5 machine-release inputs and launch blind predictions.

Usage: paper_p5_final_run.py RUN freeze|api|raw. Each prediction worker verifies
the input release before reading only public questions and image pixels.
"""
import argparse
from pathlib import Path

from mirrorframe.io import sha256
from native_answer_rl import forward
from paper_p4_sft import idle
from paper_p5_final_api import collect_verified
from paper_p5_sources import load, rows, store
from score_native_gain_gate import rotations

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'artifacts/runs'
COLLECTION = RUNS / 'p5_collection_20261209T005550Z_pengxingchen-91'
PUBLIC = RUNS / 'p5_final_preflight_20261209T150306Z_pengxingchen-91'
AUDIT = '3968f0faa06153a7f48800782debab38e3041fa84dc2b865835b5b3b77b60feb'


def bound_inputs():
    if sha256(PUBLIC / 'audit.json') != AUDIT:
        raise ValueError('changed public input audit')
    audit = load(PUBLIC / 'audit.json')
    for path, digest in [(PUBLIC / 'metadata_group_proposal.json', audit['proposal_sha256']),
                         (COLLECTION / 'method_freeze.json', audit['method'])]:
        if sha256(path) != digest:
            raise ValueError(str(path))
    corpus = {}
    for frame in ('body', 'screen'):
        path = PUBLIC / (frame + '_inputs.jsonl')
        if sha256(path) != audit['inputs'][path.name]:
            raise ValueError(str(path))
        corpus[frame] = rows(path)
        for item in corpus[frame]:
            if set(item) != {'id', 'question', 'options', 'image', 'image_sha256'} or sha256(Path(item['image'])) != item['image_sha256']:
                raise ValueError('public item binding')
    return audit, corpus


def raw(run, corpus, assets):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    gpu, _ = idle()
    for size in ('4B', '9B'):
        base = Path('/root/nas/model') / ('Qwen3.5-' + size)
        proc = AutoProcessor.from_pretrained(base, local_files_only=True)
        proc.image_processor.max_pixels = 262144
        proc.image_processor.size['longest_edge'] = 262144
        weights = sorted(Path(p) for p in assets if p.endswith('/adapter_model.safetensors')
                         and (('p4_9b_' in p) == (size == '9B')))
        if len(weights) != 3:
            raise ValueError('adapter bank')
        for adapter in [None, *weights]:
            seed = adapter.parent.parent.name if adapter else 'base'
            folder = run / 'raw' / size / seed
            folder.mkdir(parents=True)
            model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16,
                     device_map={'': 0}, attn_implementation='sdpa', local_files_only=True)
            if adapter:
                model = PeftModel.from_pretrained(model, adapter.parent, is_trainable=False)
            model.eval()
            with torch.inference_mode(), (folder / 'scores.jsonl').open('x', buffering=1) as stream:
                import json
                for items in corpus.values():
                    for item in items:
                        scores = [forward(model, proc, dict(item, options=opts)).tolist()
                                  for _, _, opts in rotations(item['options'])]
                        stream.write(json.dumps(dict(id=item['id'], scores=scores)) + '\n')
            store(folder / 'seal.json', dict(release=sha256(run/'protocol.json'), gpu=gpu,
                                            rows=sha256(folder/'scores.jsonl'), adapter=str(adapter)))
            del model
            torch.cuda.empty_cache()


def main(run, mode):
    audit, corpus = bound_inputs()
    plan = load(COLLECTION/'method_freeze.json')
    protocol = dict(audit=AUDIT, method=audit['method'], inputs=audit['inputs'],
                    groups=audit['proposal_sha256'], group_count=233, label_origin='Gemini 3.8 Flash',
                    interpretation='metadata clusters; Gemini direct measures same-model agreement',
                    worker=sha256(Path(__file__)), api_worker=sha256(Path(__file__).with_name('paper_p5_final_api.py')))
    if mode == 'freeze':
        for p, digest in plan['assets'].items():
            if sha256(Path(p)) != digest:
                raise ValueError(p)
        store(run/'protocol.json', protocol)
        return
    if load(run/'protocol.json') != protocol:
        raise ValueError('frozen protocol differs')
    if mode == 'api':
        collect_verified(COLLECTION, corpus, sha256(run/'protocol.json'), run/'direct')
    else:
        raw(run, corpus, plan['assets'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('mode', choices=('freeze', 'api', 'raw'))
    args = parser.parse_args()
    main(args.run, args.mode)
