"""Compare S2 and the S3 baselines on exactly matched questions.

Usage: S2_RUN S3A_RUN NEW_DIRECTORY. Recompute S2 decisions, pin archived
predictions and validate image, question, group and option identity before
offline scoring. No combined answer is selected, trained or fed to a model.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from v4_s2_replay import baselines, decide, hypotheses
from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3_score import SEED
from v4_s3d_scene_score import pair_ids
from v4_s3f_compare import difference

ROOT = Path('reports')
PINS = {
    'v4_s0_diagnostics/audit.json':'bd7f0eaac6602de48e0ccf2b3c3f4d38f39f8bcd887b455e3ce5b076b3877259',
    'v4_s2_verification/audit.json':'10109c406a58dde1d43444b13a30dd79e8c91ca36ce7185234239daad8949477',
    'v4_s3f_sympl/matched/audit.json':'15887e99b717eec8040b5bfaf0c860b47cb8dad4148fc3bc40b4314374dd855e',
    'v4_s3g_specialist/HSSD/audit.json':'48206bc2c4d9b5e5c9f41c0676996a421a99e7bff790b19780c4c60e5cf7f5c5',
    'v4_s3h_spatial/protocol.md':'7b1674425649bd2d9914b21b550e4bf591b43806f0eec4beb153194dba86c964'}
MODELS = ('Qwen2.5-VL-7B-Instruct','Qwen3.5-4B')
RULES = ('none','margin','info','all')
REAL = ('sympl','analytic','pixel','s3d','color','raw')
SYNTH = ('direct','displayed','s3d')
RELATIONS = {'orientation_on_the_left':('REL_LR',['on the left','on the right']),
             'orientation_in_front_of':('REL_VIS',['in front of','behind'])}


def fingerprint(records):
    return dict(Counter((r['dataset'],r['subset']) for r in records))


def align(q, item, question):
    relation, options = RELATIONS[item['subset']]
    if (len(item['assets'])!=1 or q['sha']!=item['assets'][0]['image_sha256'] or
            q['group']!=item['group'] or q['query']!=question or question['options']!=options or
            relation!=q['relation'] or item['train_overlap']):
        raise ValueError('mismatched or exposed item')


def verify_s2(folder, audit, index, questions):
    def read(key):
        return json.loads(checked(folder/key,audit['artifacts'][key]))
    for name,digest in audit['code'].items():
        checked(Path(name),digest)
    queries = read('queries.json')
    rows = read('decisions.json')
    views = map(json.loads,checked(folder/'views.jsonl',audit['artifacts']['views.jsonl']).splitlines())
    schedule = read('schedule.json')
    answers, costs = {}, {}
    for j,(q,r,v) in enumerate(zip(queries,rows,views,strict=True)):
        i = q['id']
        if i in answers or r['id']!=i or v['id']!=i or r['states']>8:
            raise ValueError('misaligned S2')
        align(q,index[i],questions[i])
        first = baselines(q)['first']
        if first!=r['base']['first']:
            raise ValueError('first choice')
        answers[i] = dict(first=first)
        costs[i] = {}
        p = hypotheses(q['pairs'],q['objects'],q['relation'])
        for name in RULES:
            old = r['rules'][name]
            actions = old['actions']
            if sorted(actions)!=sorted(k for k,ids in schedule[name].items() if j in ids):
                raise ValueError('incorrect schedule')
            value, prob = decide(q,p,actions,v)
            if (value,prob)!=(old['y'],old['p']):
                raise ValueError('S2 replay drift')
            answers[i][name]=value
            costs[i][name]=actions
    expected = {i for i,x in index.items() if x['dataset'] in ('3DSRBench','HSSD')
                and x['subset'] in RELATIONS and not x['train_overlap']}
    if set(answers)!=expected or len(expected)!=915:
        raise ValueError('incomplete intersection')
    return answers,costs


def probes(ids, audit):
    def load(name):
        rel = 'replay/'+name+'.npz'
        path = Path(audit['run'])/rel
        if sha(path)!=audit['sha256'][rel]:
            raise ValueError('probe source')
        return np.load(path,allow_pickle=False)
    with load('axes') as z:
        names = z['ids'].tolist()
        if len(set(names))!=len(names):
            raise ValueError('probe duplicates')
        pos = {i:k for k,i in enumerate(names)}
    ix = [pos[i+'-clean'] for i in ids]
    result = {i:{} for i in ids}
    for model in MODELS:
        with load(model) as z:
            matrix = z['Probe-Allo'][:,ix,0]
            if matrix.shape!=(3,915) or not np.isin(matrix,[-1,0,1]).all():
                raise ValueError('unexpected probe outputs')
            for i,v in zip(ids,matrix.T,strict=True):
                result[i][model]=v.astype(int).tolist()
    return result


def sealed(name,audit):
    data = gzip.decompress((ROOT/name/'predictions.json.gz').read_bytes())
    if 'files' in audit:
        from hashlib import sha256
        if sha256(data).hexdigest()!=audit['files']['predictions.json']:
            raise ValueError('S3f predictions')
        return json.loads(data)['predictions']
    if (sha(ROOT/name/'predictions.json.gz')!=audit['predictions'] or
            audit['columns']!=['geometry','strict','displayed']):
        raise ValueError('S3g predictions')
    return json.loads(data)


def joined(folder,scope):
    pins = [checked(ROOT/key,value) for key,value in PINS.items()]
    old, s2, real, synthetic = map(json.loads,pins[:4])
    if real['scope']!=SCOPE_SHA or synthetic['scope']!=SCOPE_SHA:
        raise ValueError('scope')
    index,q = (inputs(scope,n) for n in ('index.json','questions.json'))
    answers, costs = verify_s2(folder,s2,index,q)
    historical = probes(sorted(answers),old)
    f = sealed('v4_s3f_sympl/matched',real)
    g = sealed('v4_s3g_specialist/HSSD',synthetic)
    for i,row in answers.items():
        if index[i]['dataset']=='3DSRBench':
            row.update({m:f[i][m] for m in REAL})
        else:
            joint,strict,displayed=g[i]
            row.update(s3d=joint,direct=strict[0],displayed=displayed[0])
        if any(v not in (-1,0,1) for v in row.values()):
            raise ValueError('unsupported outcome')
    original = json.loads(checked(ROOT/'v4_s2_verification/3dsr.json',s2['files']['3dsr.json']))
    gold = inputs(scope,'gold.json')
    for m in ('first',*RULES):
        if sum(r[m]==gold[i] for i,r in answers.items())!=original['metrics'][m]['correct']:
            raise ValueError('old score')
    for m in MODELS:
        if [sum(v[m][j]==gold[i] for i,v in historical.items()) for j in range(3)]!=original['historical'][m]['Probe-Allo']['hits']:
            raise ValueError('historical counts')
    all3d = {i for i,r in index.items() if r['dataset'] in ('3DSRBench','HSSD')}
    pairs = pair_ids(index,all3d,gold)
    return answers,costs,historical,index,gold,pairs


def clustered(groups,delta):
    """Average seed correctness inside each item before source resampling."""
    _,ix = np.unique(groups,return_inverse=True)
    sizes = np.bincount(ix)
    totals = np.bincount(ix,weights=delta)
    samples = []
    rng = np.random.default_rng(SEED)
    for _ in range(40):
        draw = rng.integers(len(sizes),size=(250,len(sizes)))
        samples.extend(100*totals[draw].sum(1)/sizes[draw].sum(1))
    return dict(net_pp=100*float(np.mean(delta)),ci95_pp=np.quantile(samples,[.025,.975]).tolist())


def compare(ids,index,gold,hits):
    base = hits['none']
    groups = [index[i]['group'] for i in ids]
    return {k:dict(correct=h.sum(0).tolist(),mean_correct=float(h.sum(0).mean()),
                   posterior_minus=clustered(groups,base[:,0]-h.mean(1)))
            for k,h in hits.items()}


def pair_report(ids,pairs,hits,index,gold):
    pos={i:k for k,i in enumerate(ids)}
    selected=[(i,j) for i,j in pairs if i in pos and j in pos]
    if any(index[i]['group']!=index[j]['group'] for i,j in selected):
        raise ValueError('cross-source mirror pair')
    if len({i for p in selected for i in p})!=2*len(selected):
        raise ValueError('duplicate mirror pair')
    out=dict(unpaired=len(ids)-2*len(selected))
    for k in ('all','change','preserve'):
        subset=[(i,j) for i,j in selected if k=='all' or (gold[i]!=gold[j])==(k=='change')]
        if not subset:
            continue
        left,right = zip(*subset)
        joint = {m:h[[pos[i] for i in left]]*h[[pos[i] for i in right]] for m,h in hits.items()}
        out[k]=dict(n=len(left),scores=compare(left,index,gold,joint))
    return out


def summarize(ids,index,gold,answers,costs,historical,pairs,control):
    ids=sorted(ids)
    y=np.array([gold[i] for i in ids])
    methods=tuple(answers[ids[0]])
    hits={k:(np.array([answers[i][k] for i in ids])==y).astype(int)[:,None] for k in methods}
    hits.update({k:(np.array([historical[i][k] for i in ids])==y[:,None]).astype(int) for k in MODELS})
    records=compare(ids,index,gold,hits)
    deltas={m:difference(ids,index,answers,gold,'none',m) for m in methods if m!='none'}
    if any(records[m]['posterior_minus']['ci95_pp']!=v['delta']['ci95_pp'] for m,v in deltas.items()):
        raise ValueError('paired score mismatch')
    for m in methods:
        records[m]['available']=sum(answers[i][m]>=0 for i in ids)
    for m in RULES:
        records[m]['actions']=Counter(a for i in ids for a in costs[i][m])
    common_wrong=(hits['none'][:,0]==0)&(hits[control][:,0]==0)
    recovery={m:dict(fixes_shared_miss=int(hits[m][common_wrong,0].sum()),
                     harms_posterior=deltas[m]['delta']['wins'],
                     fixes_posterior=deltas[m]['delta']['losses']) for m in RULES[1:]}
    return dict(n=len(ids),groups=len({index[i]['group'] for i in ids}),scores=records,
                posterior_minus=deltas,shared_misses=int(common_wrong.sum()),control=control,
                recovery=recovery,mirror=pair_report(ids,pairs,hits,index,gold))


def evaluate(folder,scope,out):
    answers,costs,historical,index,gold,pairs=joined(folder,scope)
    result={}
    for ds,control in [('3DSRBench','sympl'),('HSSD','direct')]:
        pop=[i for i in answers if index[i]['dataset']==ds]
        for key in ('all',*RELATIONS):
            ids=[i for i in pop if key=='all' or index[i]['subset']==key]
            result[ds+'/'+key]=summarize(ids,index,gold,answers,costs,historical,pairs,control)
    out.mkdir(parents=True)
    data={i:dict(answers=r,probes=historical[i],actions=costs[i]) for i,r in answers.items()}
    file=out/'predictions.json.gz'
    file.write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    h=write(out/'results.json',result)
    print(write(out/'audit.json',dict(pins=PINS,scope=SCOPE_SHA,script=sha(Path(__file__)),
            bootstrap=dict(samples=10000,seed=SEED),results=h,predictions=sha(file),
            historical_seeds=[20261125,20261126,20261127],evidence_verified=False)))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
