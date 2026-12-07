"""Run three frozen SFT adapters on unmarked crops for the RO ablation.

Usage: paper_p1_crop.py RUN. Input geometry comes from the exact released marked
view. Only raw pixels within the same crop are presented, at every cyclic order.
"""
import json
from pathlib import Path
import sys
from PIL import Image

from native_chain_scores import SEEDS, load_new_model, rotations
from native_answer_rl import forward
from paper_p1_direct import INPUT, MODELS, digest, save
from paper_p1_evidence import read

UPSTREAM = Path('/root/nas/spatialframe_tasks/native-sft-seeds-v1/artifacts/runs/native_sft_seeds_20261124T170415Z_pengxingchen-91')


def collect(run, seed):
    adapter=UPSTREAM/str(seed)/'adapter'
    out=run/'crop'/str(seed)
    hashes={str(p):digest(p) for p in [adapter/'adapter_model.safetensors', adapter/'adapter_config.json',
             Path(__file__), INPUT/'dev.json', INPUT/'test.json']}
    identity=out/'source_freeze.json'
    if identity.exists(): assert json.loads(identity.read_text())==hashes
    else: save(identity,hashes)
    model,proc,gpu=load_new_model(MODELS/'Qwen3.5-4B',adapter)
    import torch
    with torch.inference_mode():
        for split in ('dev','test'):
            rows=json.loads((INPUT/(split+'.json')).read_text())
            bank = run/'ablation_inputs'/str(seed)/(split+'.json')
            assert digest(bank)==read(run/'ablation_inputs/seal.json')[str(bank.relative_to(run))]
            for i,(row,prior) in enumerate(zip(rows,read(bank),strict=True)):
                assert row['id']==prior['id']
                path=out/split/(row['id']+'.json')
                if path.exists(): continue
                scores=[]
                source='direct_on_skip' if not prior['route'] else 'direct_on_unavailable'
                if prior['route'] and row['observation'] and row['crop']:
                    assert digest(Path(row['image']))==row['image_sha256']
                    with Image.open(row['image']) as im: whole=[0,0,*im.size]
                    if list(row['crop'])==whole:
                        source='identical_full_frame_physical_forwards'
                        scores=[dict(shift=v['shift'],order=v['original_slot'],logits=v['direct']) for v in prior['values']]
                    else:
                        source='physical_unmarked_crop_forwards'
                        for shift,order,opts in rotations(row['options']):
                            value=forward(model,proc,dict(image=row['image'],crop=row['crop'],question=row['question'],options=opts))
                            scores.append(dict(shift=shift,order=order,logits=value.tolist()))
                save(path,dict(id=row['id'],image_sha256=row['image_sha256'],crop=row['crop'],source=source,scores=scores))
                if i%100==0: print(seed,split,i,flush=True)
    save(out/'seal.json',{str(p.relative_to(out)):digest(p) for p in sorted(out.glob('*/*.json'))})


if __name__=='__main__':
    collect(Path(sys.argv[1]),int(sys.argv[2]))
