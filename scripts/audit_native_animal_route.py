"""Score public-domain answer routing on prior immutable native predictions.

Usage: audit_native_animal_route.py NEW_DIRECTORY. The gate consumes the public
human/animal field used by the tool pipeline; gold is joined only for scoring.
"""
import argparse
from collections import defaultdict
from pathlib import Path

from mirrorframe.evaluate import bootstrap
from mirrorframe.io import sha256, read_jsonl, write_json, write_jsonl
from native_four_choice_rl import PREVIOUS, RELEASE
from native_answer_rl import DATA, TOOL, SEEDS, read


def audit(out):
    protocol=read(TOOL/'protocol.json')
    packet=Path('artifacts/runs/native_tool_val_20261121T024424Z_pengxingchen-91/packet.jsonl')
    assert sha256(packet)==protocol['packet_sha256']
    meta={r['id']:r for r in read_jsonl(packet)}
    views=read_jsonl(PREVIOUS/'val_views.jsonl')
    assert sha256(PREVIOUS/'val_views.jsonl')==read(RELEASE/'bindings.json')['val_views.jsonl']
    sources={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    gold=read_jsonl(DATA/'val_gold.jsonl')
    all_rows=[]
    scores={}
    changes={}
    deltas=defaultdict(lambda:defaultdict(list))
    for seed in SEEDS:
        arms={}
        for a in ('RL','SFT'):
            name=f'{a}_{seed}'
            f=RELEASE/(name+'.jsonl')
            assert sha256(f)==read(RELEASE/'audit.json')['models'][name]['predictions_sha256']
            arms[a]=read_jsonl(f)
        counts=defaultdict(int)
        changed=defaultdict(lambda:defaultdict(int))
        for r,g,rl,sft in zip(views,gold,arms['RL'],arms['SFT'],strict=True):
            ident=r['id']
            assert g['id']==rl['id']==sft['id']==ident
            assert r['question']==meta[ident]['question'] and r['options']==meta[ident]['options']
            animal=meta[ident]['category']=='animal'
            init='ABCD'[r['reference'].index(max(r['reference']))]
            for row in (rl,sft):
                assert row['prediction']=='ABCD'[row['logits'].index(max(row['logits']))]
            pred={'init':init,'rl':rl['prediction'],'sft':sft['prediction'],
                  'animal_rl_init':rl['prediction'] if animal else init,
                  'animal_sft_init':sft['prediction'] if animal else init,
                  'animal_rl_human_sft':rl['prediction'] if animal else sft['prediction']}
            all_rows.append(dict(id=ident,seed=seed,category=meta[ident]['category'],predictions=pred))
            ok={k:int(v==g['answer']) for k,v in pred.items()}
            for k,v in ok.items():counts[k]+=v
            for a,b in [('animal_rl_init','init'),('animal_rl_init','rl'),('animal_rl_init','animal_sft_init'),
                        ('animal_rl_human_sft','sft')]:
                delta=ok[a]-ok[b];key=a+'-'+b
                deltas[key][ident].append(delta)
                changed[key]['fixed']+=int(delta==1)
                changed[key]['broken']+=int(delta==-1)
        scores[seed]=dict(counts)
        changes[seed]=changed
    cis={}
    for k,ds in deltas.items():
        groups=defaultdict(list)
        for ident,values in ds.items():groups[sources[ident]].append(sum(values)/len(values))
        cis[k]=bootstrap(groups)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'metrics.json',dict(counts=scores,changes=changes,ci95=cis,packet_sha256=sha256(packet)))
    write_jsonl(out/'paired.jsonl',all_rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    audit(p.parse_args().out)
