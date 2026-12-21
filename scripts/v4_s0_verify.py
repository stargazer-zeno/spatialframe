"""Audit V4-S0 run arrays and compare diagnostic AUCs. Usage: RUN NEW_REPORT_DIR.

Recompute accuracy, action cost, repairs, harms, candidate coverage and paired
source-group uncertainty from recorded predictions. No model calls or tuning.
"""
import hashlib
import shutil
import sys
from pathlib import Path
import numpy as np
from v4_s0_replay import inputs, read, write, s, SEAL, LR, FRONT, CE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def auc(score,y,w):
    """Mann–Whitney AUC including ties, vectorized over bootstrap weights."""
    ranks = np.unique(score,return_inverse=True)[1]
    def bins(mask):
        return np.stack([np.bincount(ranks[mask],row[mask],minlength=ranks.max()+1)
                         for row in w])
    pos,neg = bins(y),bins(~y)
    return (pos*(neg.cumsum(axis=1)-.5*neg)).sum(1)/(pos.sum(1)*neg.sum(1))


def compare(rows,public,gold):
    sample = [r for r in rows if len(r['pairs'])>1]
    y = np.array([r['proposal']==gold[r['id']]['answer_index'] for r in sample])
    group = np.unique([public[r['id']]['source_group'] for r in sample],return_inverse=True)[1]
    n = int(group.max()+1)
    rng = np.random.default_rng(20260920)
    w = np.vstack([np.ones(n),*[np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(2000)]])[:,group]
    def stat(a):
        return [float(a[0]),*np.percentile(a[1:],[2.5,97.5]).tolist()]
    vote = np.array([np.mean([p[2]==r['proposal'] for p in r['pairs']]) for r in sample])
    scores = dict(agreement=vote,raw_margin=np.array([r['unmasked'] for r in sample]),
                  count=-np.array([len(r['pairs']) for r in sample]))
    a = {k:auc(v,y,w) for k,v in scores.items()}
    def rate(mask):
        return (w[:,mask]*y[mask]).sum(1)/w[:,mask].sum(1)
    return dict(n=len(sample),groups=n,gap=stat(rate(vote==1)-rate(vote!=1)),
                **{k:stat(v) for k,v in a.items()},
                vs_raw=stat(a['agreement']-a['raw_margin']),vs_count=stat(a['agreement']-a['count']))


def verify(run,dest):
    public,gold,axes = inputs()
    geom,replay = run/'geometry',run/'replay'
    stats = read(geom/'geometry.json')
    cand = read(geom/'candidates.json')
    with np.load(replay/'axes.npz') as z:
        ids = z['ids'].tolist()
        require(ids==read(s.S3/'blind/order.json'),'axes')
        for k,ix in axes.items():
            np.testing.assert_array_equal(ix,z[k])
    require(len(cand)==915 and {r['id'] for r in cand}=={ids[i][:-6] for k in (LR,FRONT) for i in axes[k]},'coverage')
    contrast = compare(cand,public,gold)
    for k in [1,3,8]:
        sub=stats['E04_E05']['both'][str(k)]
        for name,size in [('first',1),('oracle',k)]:
            require(sum(gold[r['id']]['answer_index'] in {p[2] for p in r['pairs'][:size]}
                        for r in cand)==sub[name],name)
    for k in ('raw_margin','agreement'):
        np.testing.assert_allclose(contrast[k][0],stats['E04_E05']['both']['8']['auc'][k])
    flags=read(geom/'metadata_changes.json')
    require(len(flags)==stats['E07']['all']['spec'] and
            sum(len(set(r['frame']))+len(set(r['relation']))>2 for r in flags)==stats['E07']['all']['either'],'parser')
    polar=read(geom/'polarity.json')
    require(len(polar)==300 and sum(gold[r['id']]['answer_index'] in (r['clean'],r['flip'])
            for r in polar)==stats['E06']['0']['oracle'],'polarity')
    cells=0
    for model in s.MODELS:
        summary = read(replay/(model+'.json'))
        with np.load(replay/(model+'.npz')) as z:
            a = {k:z[k] for k in z.files}
        for j,seed in enumerate(s.SEEDS):
            with np.load(s.S3/'policies'/model/str(seed)/'blind.npz') as z:
                for k in (s.BAL,s.DUAL,s.GEO,s.DIRECT,CE):
                    np.testing.assert_array_equal(a[k][j],z[k])
        for key,ix in axes.items():
            y=np.array([gold[ids[i][:-6]]['answer_index'] for i in ix])
            base = a[s.BAL][:,ix,0]==y
            for name,cell in summary[key]['methods'].items():
                if name=='E03-Oracle':
                    h=np.any([a[k][:,ix,0]==y for k in (s.GEO,s.DIRECT,s.DUAL)],axis=0)
                else:
                    v=a[name][:,ix]
                    h=v[:,:,0]==y
                    np.testing.assert_allclose(cell['cost'],v[:,:,3].mean()*.01)
                    if name.startswith(('E0','Probe')):
                        require(np.all(v[:,:,3]==np.choose(v[:,:,1],[0,25,100-40*v[:,:,2]])),'cost')
                        require(np.all(v[:,:,0]>=0),'missing decision')
                require(int((h & ~base).sum())==cell['fix'] and int((~h & base).sum())==cell['harm'],'counts')
                np.testing.assert_allclose(cell['seeds'],h.mean(1))
                np.testing.assert_allclose(cell['acc'],h.mean())
                cells+=1
    dest.mkdir(parents=True,exist_ok=False)
    for f in [geom/'geometry.json',*replay.glob('*.json')]:
        shutil.copyfile(f,dest/f.name)
    write(dest/'audit.json',dict(cells=cells,contrast=contrast,source=s.ROOT.as_posix(),
          base='bf4433d300b29e61be598ff97e6e9c6b637fcd2f',s4=SEAL,run=str(run.resolve()),
          scripts={p.name:digest(p) for p in Path(__file__).parent.glob('v4_s0_*.py')},
          sha256={str(p.relative_to(run)):digest(p) for p in run.rglob('*') if p.is_file()}))
    print(cells,contrast)


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
