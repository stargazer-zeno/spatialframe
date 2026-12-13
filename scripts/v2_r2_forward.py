"""Write blind local predictions and view logits for one size, seed and split.

Usage: v2_r2_forward.py RUN SIZE SEED SPLIT. Rebuild the accepted anonymous
crop from measured geometry. Fallbacks retain original frozen logits. No
evaluation labels are inputs. Times include physical view and observation costs.
"""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import torch
from PIL import Image
from peft import PeftModel
from mirrorframe.local_selector_v2 import choose, view, Selector
from paper_p2_forward import measure
from paper_p1_ablate import aligned, gate, text_body
from paper_p1_evidence import joint
from v2_r2_calibrate import option
from v2_r2_collect import ROOT, FROZEN, MODELS, read, checked, sha, save

P1 = ROOT.parent/'ag-agent-paper-v1/artifacts/runs/p1_direct_20261207T142232Z_pengxingchen-91'


def originals(size, seed, split, items):
    if size=='9B':
        spec = read(ROOT/'reports/paper_p4_scale_9b/audit.json')['forward'][seed][split]
        path = Path(spec['rows'])
        checked(path,spec['sha256'])
        return {r['id']:r['scores']['raw'] for r in map(json.loads,path.read_bytes().splitlines())}
    if split=='train':
        rows = joint.score_rows(joint.OLD,split,items,int(seed))
    else:
        path = P1/'ablation_inputs'/seed/(split+'.json')
        seal = path.parents[1]/'seal.json'
        checked(seal,'08f912919a2f1594b58c0c84fcc6ff2eec27823e4d3d1e16d0eb56c395ddd8fc')
        checked(path,read(seal)[str(path.relative_to(P1))])
        rows = [r['values'] for r in read(path)]
    return {it['id']:[v['direct'] for v in vals] for it,vals in zip(items,rows,strict=True)}


def adapter(size,seed):
    assets = read(ROOT/'reports/v2_r0_readiness/R0_readiness.json')['assets']['checked_adapters']
    weight, = [Path(p) for p in assets if p.endswith(f'/{seed}/adapter/adapter_model.safetensors')
               and ('p4_9b_' in p)==(size=='9B')]
    for p in (weight,weight.parent/'adapter_config.json'):
        checked(p,assets[str(p)])
    return weight,assets[str(weight)]


def load_adapter(local,size,seed,model=None):
    weight, digest = adapter(size,seed)
    if model is None:
        model = PeftModel.from_pretrained(local.model,weight.parent,adapter_name=seed,is_trainable=False)
    else:
        model.load_adapter(weight.parent,adapter_name=seed,is_trainable=False)
    model.set_adapter(seed)
    return model.eval(),digest


def cyclic(options, logits):
    preds = []
    for shift in range(len(options)):
        order = [(i+shift)%len(options) for i in range(len(options))]
        idx = gate.public_raw_choice(aligned(logits,shift),[text_body(options[i]) for i in order])
        preds.append(order[idx])
    return preds


@torch.inference_mode()
def collect(run,size,seed,split,loaded=None,originals_by_id=None):
    items = read(FROZEN/(split+'.json'))
    if originals_by_id is None:
        originals_by_id = originals(size,seed,split,items)
    if loaded is None:
        local = Selector(MODELS/('Qwen3.5-'+size))
        model,digest = load_adapter(local,size,seed)
        loaded = (model,local.proc,digest)
    model,proc,digest = loaded
    if [proc.tokenizer.encode(x,add_special_tokens=False) for x in 'ABCD']!=[[32],[33],[34],[35]]:
        raise ValueError('Letter axis changed')
    thresholds = read(run/'calibration.json')['sizes'][size]
    folds = {r['id']:r['fold'] for r in read(ROOT/'reports/v2_r0_readiness/train_5fold.json')}
    input_file = run/split/'observations.jsonl'
    checked(input_file,read(input_file.parent/'observations_manifest.json')['sha256'])
    out = run/'blind'/size/seed/split
    out.mkdir(parents=True,exist_ok=False)
    # A fixed evaluation sample measures cold fallback forwards separately from
    # the timed production replay, without feeding probe logits into decisions.
    probe_ids = set(sorted((it['id'] for it in items), key=lambda key:
        hashlib.sha256(('R2-latency-v1/'+key).encode()).digest())[:20]) if split!='train' else set()
    with (out/'rows.jsonl').open('x') as stream:
        for it,rec in zip(items,map(json.loads,input_file.read_bytes().splitlines()),strict=True):
            key = it['id']
            if key!=rec['id'] or it['image_sha256']!=rec['image_sha256']:
                raise ValueError('Unbound observations')
            cut = thresholds['folds'][folds[key]] if split=='train' else thresholds['final']
            k = choose(rec['scores'],cut['accept'],cut['gap'])
            start = perf_counter()
            vote = None
            cost = {}
            raw = originals_by_id[key]
            logits = raw
            if k is not None:
                c = rec['candidates'][k]
                checked(Path(it['image']),it['image_sha256'])
                with Image.open(it['image']) as src:
                    crop = view(src.convert('RGB'),rec['owners'][c['owner_index']]['box'],c['box'])
                cost = measure(model,proc,[crop],it,None)
                logits = cost.pop('logits')
                vote = option(it,c)
            preds = cyclic(it['options'],raw) if vote is None else [vote]*len(it['options'])
            elapsed = perf_counter()-start
            probe_seconds = None
            if key in probe_ids:
                probe_seconds = elapsed + rec['observation_seconds']
                if vote is None:
                    probe_start = perf_counter()
                    with Image.open(it['image']) as src:
                        measure(model,proc,[src.convert('RGB')],it,None)
                    probe_seconds += perf_counter()-probe_start
            stream.write(json.dumps(dict(id=key,logits=logits,predictions=preds,selected=k,vote=vote,
                raw_reused=vote is None,uncached_sample_seconds=probe_seconds,view_cost=cost,observation_seconds=rec['observation_seconds'],
                readout_seconds=elapsed))+'\n')
    save(out/'manifest.json',dict(rows=len(items),sha256=sha(out/'rows.jsonl'),adapter=digest))


if __name__=='__main__':
    collect(Path(sys.argv[1]),*sys.argv[2:])
