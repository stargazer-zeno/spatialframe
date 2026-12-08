"""Replay sealed P3a policies on dev/test and seal decisions before scoring.

Usage: RUN P1_RUN. Only public question/options/raw logits enter inference. The
blind compact JSONL stores action bits in protocol order and both frozen answers.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from paper_p1_direct import INPUT,digest,save
from paper_p1_evidence import read
from paper_p3a_policy import SEEDS,gate,neighbors,utilities,action


def evaluate(run,p1):
    cfg=read(run/'protocol.json')
    assert digest(run/'protocol.json')==read(run/'protocol_seal.json')['protocol.json']
    assert digest(run/'bank.json')==cfg['raw_bank_hash'] and digest(run/'oof.json')==cfg['oof_hash']
    assert digest(Path(__file__).with_name('paper_p3a_policy.py'))==cfg['worker']
    models=read(run/'bank.json');oof=read(run/'oof.json')
    names=list(cfg['configs'][str(SEEDS[0])]['points'])
    assert all(list(v['points'])==names for v in cfg['configs'].values())
    save(run/'columns.json',names)
    for split,expected in [('dev',556),('test',1107)]:
        items=read(INPUT/(split+'.json'))
        with gzip.open(run/(split+'_blind.jsonl.gz'),'wt') as stream:
            for j,seed in enumerate(SEEDS):
                s=str(seed);conf=cfg['configs'][s];model=models[s]
                p=p1/'ablation_inputs'/s/(split+'.json')
                assert digest(p)==read(p1/'ablation_inputs/seal.json')[str(p.relative_to(p1))]
                bank=read(p)
                p=p1/'ablations'/s/(split+'.json')
                assert digest(p)==read(p.parent/'seal.json')[split]
                answers=read(p);assert len(answers)==len(items)==expected
                query=[]
                for it,d in zip(items,bank,strict=True):
                    assert it['id']==d['id']
                    query.append((it['question'],it['options'],gate.rotations([v['direct'] for v in d['values']]).features))
                idx,sim=neighbors(model['features'],query)
                u=utilities(idx,sim,np.array(model['gains']),conf['k']);raw=np.array([q[2] for q in query])
                acts=np.stack([action(conf['points'][name],u,raw) for name in names],axis=1)
                packed=np.packbits(acts,axis=1)
                random={}
                for label,name in cfg['picks'].items():
                    rng=np.random.default_rng(20260920+seed)
                    pcall=oof[name][j]['rate']
                    random[label]=(rng.random((128,expected))<pcall).sum(axis=0)
                for i,(it,a) in enumerate(zip(items,answers,strict=True)):
                    pd=a['predictions'];old=a['request']
                    skip=pd['SFT-Cyclic'];call=pd['Always-Call']
                    assert a['id']==it['id'] and (call if old else skip)==pd['Init']
                    row=dict(id=it['id'],group=it['source_group'],split=split,seed=seed,init_call=old,skip=skip,call=call,
                        public_features=raw[i].tolist(),local_advantage=u[i].tolist(),bits=packed[i].tobytes().hex(),
                        random={k:int(v[i]) for k,v in random.items()})
                    stream.write(json.dumps(row,separators=(',',':'))+'\n')
    save(run/'blind_seal.json',{n:digest(run/n) for n in ('dev_blind.jsonl.gz','test_blind.jsonl.gz','columns.json','protocol.json')})


if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
