"""Independently replay logged GRPO draws on CPU without reading evaluation answers.

Called by interactive_grpo_audit.py before evaluation. A direct invocation takes
RUN, the chain subdirectory and its sampling seed. It reads saved selected-action
log probabilities and the checkpoint RNG state, and reports replay coverage.
"""
import argparse
import json
from pathlib import Path
import torch

def draw(gen, indices, logp, size, initial):
    weights=torch.full((size,),float('nan'),dtype=torch.float32)
    for i,z in zip(indices,logp,strict=True):
        value=torch.tensor(z,dtype=torch.float32).exp()
        if not torch.isnan(weights[i]) and weights[i]!=value:
            raise ValueError('A shared action has inconsistent behavior probabilities')
        weights[i]=value
    unseen=weights.isnan()
    if initial is not None:
        logits=torch.zeros(size)
        logits[initial]=1/.8
        anchored=logits.softmax(0)
        if not torch.allclose(weights[~unseen],anchored[~unseen],atol=2e-6,rtol=0):
            raise ValueError('The first batch does not reproduce the frozen anchor')
        weights=anchored
    elif unseen.sum()>1:
        # The generator advances according to the shape and draw count. No outcome
        # is inferred where the selected-action logs leave multiple unknown weights.
        torch.multinomial(torch.ones(size),len(indices),True,generator=gen)
        return 0
    else:
        weights[unseen]=(1-weights.nansum()).clamp(min=0)
    actual=torch.multinomial(weights,len(indices),True,generator=gen).tolist()
    if list(indices)!=actual:
        raise ValueError(f'Sampling replay mismatch {indices} versus {actual}')
    return len(indices)


def check_seed(run,folder,seed):
    cp=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
    sizes={r['id']:len(r['options']) for r in json.loads((run/'train.json').read_text())}
    g=torch.Generator().manual_seed(seed)
    counts=dict(routes=0,answers=0,trajectories=0,batches=cp['batch'])
    for b in range(cp['batch']):
        records=json.loads((folder/'steps'/f'{b:04}.json').read_text())
        for t in records['trace']:
            moves=t['moves']
            first=b==0
            counts['trajectories']+=len(moves)
            counts['routes']+=draw(g,moves,[v[0] for v in t['old']],2,t['init'][0] if first else None)
            for m in sorted(set(moves)):
                ix=[i for i,v in enumerate(moves) if v==m]
                counts['answers']+=draw(g,[t['picks'][i] for i in ix],[t['old'][i][1] for i in ix],
                                      sizes[t['id']],t['init'][1+m] if first else None)
    assert torch.equal(g.get_state(),cp['rng'])
    return dict(counts,final_rng_matches=True,answer_draws_with_partial_probabilities=counts['trajectories']-counts['answers'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('tag')
    parser.add_argument('seed',type=int)
    a=parser.parse_args()
    print(json.dumps(check_seed(a.run,a.run/a.tag/'grpo',a.seed)))
