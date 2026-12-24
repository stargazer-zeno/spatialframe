"""Fit five fixed-budget V5 probes or emit blind predictions on frozen features.

Usage from the repository root:
  python scripts/v5_probe.py train --features TRAIN --gold train.jsonl --out FIT --device cuda:0
  python scripts/v5_probe.py eval --features DEV --fit FIT --out PRED --device cuda:0
Resume to a new FIT directory with --resume OLD_FIT and the total epoch count.
One atomic last.pt contains all five heads and optimizer states at an epoch boundary.
Only training reads supervision. Evaluation writes six id/pred JSONL files.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ.setdefault('TORCH_COMPILE_DISABLE', '1')
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mirrorframe import reference_frame_v5 as frame


OBJECTIVES = {
    'direct-mlp': ('answer',),
    'answer': ('answer',),
    'geometry': ('answer', 'geometry'),
    'consistency': ('answer', 'geometry', 'consistency'),
    'interchange': ('answer', 'geometry', 'interchange'),
}
HIDDEN, BATCH = 256, 32
OPT = dict(lr=1e-3, weight_decay=0.01, foreach=False, fused=False)


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, record):
    path.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + '\n')


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def finite(tensor, name):
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f'non-finite {name}')


def binary(tensor, name):
    if not ((tensor == 0) | (tensor == 1)).all().item():
        raise ValueError(f'nonbinary {name}')


def cache(root):
    ids, features, direct, hashes = [], [], [], {}
    binding = None
    for path in sorted(root.glob('part-*.pt')):
        hashes[path.name] = digest(path)
        shard = load(path)
        if set(shard) != {'ids', 'features', 'direct', 'binding'}:
            raise ValueError(f'unexpected feature fields in {path.name}')
        keys, x, raw = shard['ids'], shard['features'], shard['direct']
        if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k for k in keys):
            raise ValueError('invalid scene ids')
        if (x.ndim != 4 or x.shape[:3] != (len(keys), 2, 4) or x.shape[3] < 1
                or x.dtype != torch.float32 or raw.shape != x.shape[:3]):
            raise ValueError('invalid cache shape or dtype')
        if binding is None:
            binding = shard['binding']
        if (not isinstance(binding, str) or not binding or shard['binding'] != binding
                or (features and features[0].shape[-1] != x.shape[-1])):
            raise ValueError('mixed feature bindings or widths')
        finite(x, 'features')
        binary(raw, 'direct')
        ids.extend(keys)
        features.append(x)
        direct.append(raw.long())
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('empty cache or duplicate ids')
    return ids, torch.cat(features), torch.cat(direct), binding, hashes


def supervision(path, ids):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['id'] in rows:
                raise ValueError('duplicate training id')
            rows[row['id']] = row
    if not set(ids) <= rows.keys():
        raise ValueError('missing training id')
    d, f, y = (torch.tensor([rows[k][name] for k in ids], dtype=torch.float32)
               for name in ('d', 'f', 'y'))
    if d.shape != (len(ids), 2, 2) or f.shape != d.shape or y.shape != (len(ids), 2, 4):
        raise ValueError('invalid training dimensions')
    for vector in (d, f):
        finite(vector, 'direction')
        if not torch.allclose(vector.norm(dim=-1), torch.ones_like(vector[..., 0]), atol=1e-4):
            raise ValueError('expected unit directions')
    binary(y, 'training answers')
    return d, f, y


def make_head(arm, width, device, seed):
    torch.manual_seed(seed)
    model = frame.FrameHead(width, HIDDEN)
    if arm == 'direct-mlp':
        model = model.net
        model[-1] = nn.Linear(HIDDEN, 1)
    return model.to(device)


def classify(arm, output):
    if arm == 'direct-mlp':
        return frame.LOGIT_SCALE * output.squeeze(-1)
    return frame.logits(output)


def order_for(seed, epoch, n):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))


def timed(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def measured(device, start, scenes):
    seconds = timed(device) - start
    return dict(seconds=seconds, questions_per_second=8 * scenes / seconds,
                host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                      if device.type == 'cuda' else None))


def read_checkpoint(path):
    path = path / 'last.pt' if path.is_dir() else path
    return load(path), digest(path)


def train(args, ids, x, config):
    device = args.device
    d, f, y = supervision(args.gold, ids)
    config.update(gold_sha256=digest(args.gold), seed=args.seed, optimizer=OPT,
                  objectives=OBJECTIVES, train_ids=ids, hidden=HIDDEN)
    models = {arm: make_head(arm, x.shape[-1], device, args.seed) for arm in OBJECTIVES}
    optimizers = {k: torch.optim.AdamW(model.parameters(), **OPT) for k, model in models.items()}
    history, orders, parent = [], [], None
    if args.resume:
        old, parent = read_checkpoint(args.resume)
        if old['config'] != config:
            raise ValueError('resume identity mismatch')
        history, orders = old['history'], old['orders']
        if (old['epoch'] != len(orders) or len(history) != len(orders) or not orders
                or any(order_for(args.seed, i, len(ids)).tolist() != order
                       for i, order in enumerate(orders))):
            raise ValueError('invalid sampling history')
        for arm in models:
            models[arm].load_state_dict(old['heads'][arm])
            optimizers[arm].load_state_dict(old['optimizers'][arm])
        del old
    if args.epochs <= len(history):
        raise ValueError('total epochs must exceed completed epochs')
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    params = {k: sum(p.numel() for p in model.parameters()) for k, model in models.items()}
    last = args.out / 'last.pt'
    for epoch in range(len(history), args.epochs):
        order = order_for(args.seed, epoch, len(ids))
        orders.append(order.tolist())
        stats = {}
        for arm, model in models.items():
            opt = optimizers[arm]
            total = 0
            start = timed(device)
            for indices in order.split(BATCH):
                xx, dd, ff, yy = [t[indices].to(device) for t in (x, d, f, y)]
                opt.zero_grad(set_to_none=True)
                state = model(xx)
                if arm == 'direct-mlp':
                    terms = {'answer': F.binary_cross_entropy_with_logits(classify(arm, state), yy)}
                else:
                    terms = frame.loss_terms(state, dd, ff, yy)
                losses = torch.stack([terms[name] for name in OBJECTIVES[arm]])
                losses.sum().backward()
                opt.step()
                total = total + losses.detach() * len(indices)
            means = total / len(ids)
            finite(means, arm)
            stats[arm] = dict(**measured(device, start, len(ids)), loss=means.sum().item(),
                              terms=dict(zip(OBJECTIVES[arm], means.tolist())))
        history.append(dict(epoch=epoch+1, scenes=len(ids), steps=(len(ids)+BATCH-1)//BATCH,
                            arms=stats))
        for arm, model in models.items():
            for p in model.parameters():
                finite(p, arm)
                for value in optimizers[arm].state[p].values():
                    if torch.is_tensor(value):
                        finite(value, arm + ' optimizer')
        payload = dict(config=config, epoch=epoch+1, history=history, orders=orders,
                       heads={k: m.state_dict() for k, m in models.items()},
                       optimizers={k: o.state_dict() for k, o in optimizers.items()})
        tmp = last.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(last)
        print(json.dumps(history[-1], allow_nan=False), flush=True)
    return dict(config=config, parameters=params, history=history, epochs=args.epochs,
                resume_sha256=parent, checkpoint_sha256=digest(last))


@torch.inference_mode()
def evaluate(args, ids, x, direct, config):
    fit, checkpoint = read_checkpoint(args.fit)
    original = fit['config']
    for key in ('binding', 'width', 'code', 'scale'):
        if config[key] != original[key]:
            raise ValueError('incompatible evaluation ' + key)
    if set(ids).intersection(original['train_ids']):
        raise ValueError('evaluation overlaps fitted scenes')
    if fit['epoch'] != len(fit['history']) or not fit['epoch']:
        raise ValueError('incomplete checkpoint')
    if args.fit.is_dir():
        final = json.loads((args.fit / 'summary.json').read_text())
        if final['checkpoint_sha256'] != checkpoint or final['epochs'] != fit['epoch']:
            raise ValueError('not the final checkpoint')
    predictions = {'direct': direct}
    timings = {}
    for arm in OBJECTIVES:
        model = make_head(arm, x.shape[-1], args.device, original['seed'])
        model.load_state_dict(fit['heads'][arm])
        model.eval()
        start = timed(args.device)
        scores = torch.cat([classify(arm, model(part.to(args.device))) for part in x.split(BATCH)])
        finite(scores, arm)
        predictions[arm] = (scores > 0).long().cpu()
        timings[arm] = measured(args.device, start, len(ids))
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    hashes = {}
    for arm, values in predictions.items():
        path = args.out / (arm + '.jsonl')
        with path.open('x') as stream:
            for key, pred in zip(ids, values.tolist(), strict=True):
                print(json.dumps(dict(id=key, pred=pred), allow_nan=False), file=stream)
        hashes[path.name] = digest(path)
    return dict(config=config, checkpoint_sha256=checkpoint, epoch=fit['epoch'],
                scenes=len(ids), inference=timings, files=hashes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    fit = modes.add_parser('train')
    pred = modes.add_parser('eval')
    for mode in (fit, pred):
        mode.add_argument('--features', required=True, type=Path)
        mode.add_argument('--out', required=True, type=Path)
        mode.add_argument('--device', required=True, type=torch.device)
    fit.add_argument('--gold', required=True, type=Path)
    fit.add_argument('--epochs', type=int, default=20)
    fit.add_argument('--seed', type=int, default=20261224)
    fit.add_argument('--resume', type=Path)
    pred.add_argument('--fit', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.device.type == 'cuda':
        # The vendor runtime must create its allocator before resetting statistics.
        torch.cuda.set_device(args.device)
        torch.empty(1, device=args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    ids, x, direct, binding, shards = cache(args.features)
    config = dict(binding=binding, width=x.shape[-1], files=shards, batch=BATCH,
                  device=str(args.device), torch=str(torch.__version__), scale=frame.LOGIT_SCALE,
                  code={p.name: digest(p) for p in (Path(__file__), Path(frame.__file__))})
    if args.mode == 'train':
        report = train(args, ids, x, config)
    else:
        report = evaluate(args, ids, x, direct, config)
    dump(args.out / 'summary.json', report)
    print('completed', args.mode, len(ids), args.out, flush=True)
    return report


if __name__ == '__main__':
    main()
