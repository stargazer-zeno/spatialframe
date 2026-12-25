"""Verify cross-fitted predictions against all saved heads and quantify the reverse-screen control.

Run with CPU profile from repo root: python -B scripts/mq8_audit.py RUN. Post hoc only.
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
from mq8_data import read, digest, dump, DATA
from mq8_read import read_scores, targets, teacher
from mq8_score import paired, checkfit
from mq8_fit import Head,infer

root=Path(sys.argv[1])
torch.set_num_threads(1)
out={}
for m in ('q8','q4'):
    loc=root/(m+'_fit')
    conf=checkfit(loc,root)
    state=torch.load(loc/'heads.pt',map_location='cpu',weights_only=True)
    rows,use,a,w,c=read_scores(root,root/m)
    y=targets(rows,DATA)
    z=teacher(root,[r['id'] for r in rows],use)
    f=np.load(root/m/'features.npz',allow_pickle=False)
    saved=np.load(loc/'oof.npz',allow_pickle=False)
    arms=list(saved['arms'])
    seeds=list(saved['seeds'])
    folds=saved['folds']
    fold_pred=saved['pred']
    assert len(state)==84
    assert all(digest(Path('scripts')/s)==h for s,h in conf['code'].items())
    max_diff=0.
    for (k,seed,arm),params in state.items():
        is_word=arm=='word'
        h=np.stack([f[q] for q in (('word0','word0') if is_word else ('act0','idn0'))],1)
        x=np.repeat(w[:,:1],2,axis=1) if is_word else c.mean(2)
        valid=np.ones_like(use) if is_word else use
        tr=(folds!=k)&valid
        test=(folds==k)&valid
        net=Head(h.shape[-1],'cpu')
        center=params.pop('center')
        err=float(np.abs(h[tr].astype(float).mean(0)-center.numpy()).max())
        assert np.allclose(h[tr].astype(float).mean(0),center.numpy(),atol=2e-5,rtol=2e-5),err
        net.load_state_dict(params)
        scan=infer(net,center,torch.tensor(h[test]),torch.tensor(x[test],dtype=torch.float32),is_word)
        saved_probs=fold_pred[arms.index(arm),seeds.index(seed),test]
        max_diff=max(max_diff,float(abs(scan-saved_probs).max()))
        assert np.array_equal(scan[:,0]>.5,saved_probs[:,0]>.5)
        if not is_word:
            back=(folds==k)&~valid
            assert np.array_equal(fold_pred[arms.index(arm),seeds.index(seed),back,0],a[back,0])
    action=(c[:,0].mean(1)>0).astype(int)
    hard=np.where(use,action^z,a[:,0])
    rev=np.where(use,1-action,a[:,0])
    student=(fold_pred[arms.index('teacher'),:,:,0]>.5)
    item=(student==y).mean(0)
    stats={}
    for t,mask in [('disagree',use&(hard!=rev)),('agree',use&(hard==rev)),('missing',~use)]:
        stats[t]=dict(n=int(mask.sum()),tool=int((hard[mask]==y[mask]).sum()),reverse=int((rev[mask]==y[mask]).sum()),
                      original=int((a[mask,0]==y[mask]).sum()),teacher_mean_hits=float(item[mask].sum()))
    stats['hard_minus_reverse']=paired((hard==y).astype(float)-(rev==y))
    stats['teacher_minus_hard']=paired(item-(hard==y))
    stats['teacher_minus_direct']=paired(item-(a[:,0]==y))
    mismatch=((fold_pred[arms.index('permuted'),:,:,0]>.5)==y).mean(0)
    stats['teacher_minus_permuted_by_fold']=[float((item-mismatch)[folds==i].sum()) for i in range(4)]
    stats.update(replayed=len(state),max_abs_diff=max_diff)
    out[m]=stats
    print(m,stats)
dump(root/'audit.json',out)

z=np.array([r["left_index"] if r["left_index"] is not None else -1 for r in read(root/"teacher.jsonl")])
out={}
for name in ('q8','q4'):
    f=np.load(root/(name+'_fit')/'oof.npz')
    p=f["pred"]
    d={}
    for arm,t in zip(f["arms"],p):
        if arm=='word':continue
        a=(t[:,:,2]>.5).astype(int)
        d[str(arm)]={str(s):dict(n=int((z==s).sum()),agreement=(a[:,z==s]==s).sum(1).tolist()) for s in (0,1)}
    out[name]=d
    print(name,d["teacher"],d["answer"])
if (root/'visor'/'public.jsonl').is_file():
    print('overlaps VISOR / MirrorQA:', len({s["sha"] for s in read(root/"public.jsonl")} & {s["sha"] for s in read(root/"visor"/"public.jsonl")}))
dump(root/'bias.json',out)
