"""CPU scoring for S4. Run with --preflight to verify all four seals before opening labels."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/v3_s4_benchmark_eval'
ASSETS = Path('/root/nas/datasets/spatial_benchmarks_v3/v1')
S1 = ROOT / 'artifacts/runs/v3_s1_20261216T051701Z_pengxingchen-91'
S2 = ROOT / 'artifacts/runs/v3_s2_20261216T115733Z_pengxingchen-91'
S3 = ROOT / 'artifacts/runs/v3_s3_20261217T053457Z_pengxingchen-91'
PINS = {
    'v3_s0_readiness/seal.json': 'f3523f79fe9923fa4a4eb22bb77c32d0397fab2ec0dbd0341e775a133ef33435',
    'v3_s1_up_sympl/blind_seal.json': '267af15aa481f84da648b042fe043ff81d7b418cd1df4bf2959aa18413a01b45',
    'v3_s2_oof_dual_stream/seal.json': '6fb2ab34639d6b12469ebe025f7037f383e8288c78751ad4c2020a5e79626253',
    'v3_s3_symguard_rl/seal.json': 'c5daddede385a5b980623d17868a5f83f80b3e1a7f0ecd9e540855fd1c8c57e7',
}


def verify(path, expected):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f'Fingerprint mismatch: {path}')


def preflight(root=ROOT, runs=(S1, S2, S3), pins=PINS):
    seals = []
    for name, expected in pins.items():
        path = root / 'reports' / name
        verify(path, expected)
        seals.append(json.loads(path.read_bytes()))
    for run, seal in zip(runs, seals[1:]):
        if seal.get('heldout_gold_opened') is not False:
            raise ValueError('Missing blind status')
        for name, expected in seal['files'].items():
            verify(run / name, expected)
    for i, expected in enumerate(list(pins.values())[:3]):
        if seals[3][f'source_s{i}'] != expected:
            raise ValueError('Broken reference to upstream seal')
    for name, expected in seals[3]['policy_code'].items():
        verify(root / name, expected)
    verify(root/'reports/v3_s1_up_sympl/protocol_eval_v3.json', seals[1]['population'])
    return seals


def write(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write('\n')


def prepare(run):
    """Replay the S1 heading ablation before opening any external labels."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from mirrorframe.spatial_grammar_v3 import parse_spatial_query
    from mirrorframe.up_sympl_layout import render_layout
    from v3_s2_build_corpus import Inputs
    seals = preflight()
    run.mkdir(parents=True, exist_ok=False)
    order = json.loads((S3/'blind/order.json').read_bytes())
    assert len(order) == len(set(order)) == 14229
    files = sorted(S3.glob('policies/*/*/blind.npz'))
    assert len(files) == 6
    for path in files:
        with np.load(path) as z:
            a = z['SymGuard-RL-Balanced'][:, 0]
            assert len(a) == len(order)
            np.testing.assert_array_equal(a, z['SymGuard-RL-Balanced-NoEarlyExit'][:, 0])
    write(run/'preflight.json', dict(pins=PINS, files=[len(x['files']) for x in seals[1:]],
                                    rows=len(order), seed_model_matrices=len(files), prediction_differences=0))
    inp = Inputs()
    clean = {r['parent']: r for r in json.loads((S2/'eval.json').read_bytes()) if r['kind']=='clean'}
    def ablate(r):
        cache = inp.geometry(r)
        spec = parse_spatial_query(r)
        refs = cache['detections'].get(spec.ref_entity, [])
        ref = cache['objects'][refs[0]] if refs else {}
        for obj in cache['objects']:
            if 'oa' in obj:
                oa = obj['oa']
                obj['fusion'] = dict(mu_fuse=oa['mu_oa'], sigma_theta=oa['sigma_theta_oa'])
        idx = render_layout(r, [cache]).geometric_index
        return r['id'], dict(raw=idx, fused=clean[r['id']]['proposal'], ref=spec.ref_entity,
                             ref_category=ref.get('category'), frame=spec.frame)
    rows = [r for r in inp.eval if r['benchmark']=='3DSRBench' or
            (r['benchmark'],r['subset'])==('MirrorQA','test') or
            (r['benchmark'].startswith('P5') and r['subset']=='body')]
    with ThreadPoolExecutor(max_workers=6) as pool:
        raw = dict(pool.map(ablate, rows))
    write(run/'raw_geometry.json', raw)


from collections import defaultdict
import numpy as np

MODELS = ('Qwen2.5-VL-7B-Instruct', 'Qwen3.5-4B')
SEEDS = (20261125, 20261126, 20261127)
DIRECT, DET, GEO, DUAL = 'Direct-Cyclic', 'SymPL-Det', 'UP-SymPL-Geo', 'S2-Dual-Stream'
HIGH, BAL = 'SymGuard-RL-High', 'SymGuard-RL-Balanced'
GATE, RAW = 'S2-valid-3d', 'Raw-Orient-Anything'
METHODS = [DIRECT, DET, 'Kinematic-2D-Geo', GEO, DUAL, 'CE-High', 'CE-Balanced',
           'CE-Budget-Aligned', HIGH, BAL]
PAIRS = [(HIGH, m) for m in [DIRECT, DET, DUAL, 'CE-High']] + [
    (BAL, m) for m in ['CE-Budget-Aligned', DIRECT, DET, DUAL, GATE]] + [(GATE, DUAL)]
BASES = ['3DSRBench', 'COMFORT', 'CV-Bench', 'BLINK', 'MirrorQA/test', 'P5-CrossConsensus']
INVALID = {'missing_entity', 'multi_instance_ambiguous', 'unsupported_predicate'}


def error_bucket(flags, margin, heading_changed):
    if INVALID.intersection(flags):
        return 'entity'
    if 'high_orient_entropy' in flags or heading_changed:
        return 'heading'
    return 'boundary' if margin < .5 else 'residual'


def all_correct(hits):
    """Require every member of a pair or trajectory, independently per seed."""
    return hits.all(axis=-1)


def protocol_members(aliases):
    """Index every original P5 protocol question by its frozen representative."""
    reverse = defaultdict(list)
    for uid, rep in aliases.items():
        if uid == rep or rep in aliases:
            raise ValueError('Invalid P5 representative')
        reverse[rep].append(uid)
    return reverse


def load_sources():
    seals = preflight()
    public, gold = {}, {}
    for name, expected in seals[0]['manifests'].items():
        if name.startswith(('sealed_gold/', 'public_inputs/')):
            path = ASSETS / name
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(path)
            dest = gold if name.startswith('sealed_gold/') else public
            for r in map(json.loads, data.splitlines()):
                if r['id'] in dest:
                    raise ValueError('Duplicate S0 ID')
                dest[r['id']] = r
    return public, gold


def ci_matrix(values, groups):
    """Resample common source groups for all seed-averaged columns together."""
    _, inv = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inv)
    sums = np.zeros((len(sizes), values.shape[1]))
    np.add.at(sums, inv, values)
    rng = np.random.default_rng(20260920)
    draws = []
    for _ in range(40):
        sample = rng.integers(len(sizes), size=(50, len(sizes)))
        counts = np.bincount((sample + np.arange(50)[:, None]*len(sizes)).ravel(),
                             minlength=50*len(sizes)).reshape(50, -1)
        draws.append((counts @ sums) / (counts @ sizes)[:, None])
    return np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).T


def stats(h):
    per = h.mean(axis=1)
    return dict(n=h.shape[1], accuracy=float(per.mean()), per_seed=per.tolist(),
                sd=float(per.std(ddof=1)), correct=int(h.sum()))


def complete_units(pairs, public, gold):
    """Validate group identity, flip polarity, frame membership and exact angle sets."""
    for name, by_id in pairs.items():
        for members in by_id.values():
            if len({public[u]['source_group'] for _,u in members})!=1:
                raise ValueError('Inconsistent group within paired unit')
            if name.endswith('FlipEval') and len(members)==1:
                continue
            if name.endswith('Trajectory12'):
                assert {gold[u]['rotation_deg']%360 for _,u in members} == set(range(0,360,30))
            elif name.endswith('Pair'):
                assert {public[u]['subset'] for _,u in members}=={'body','screen'}
            else:
                assert {gold[u]['flipped'] for _,u in members}=={False,True}
            assert len(members)==(12 if name.endswith('Trajectory12') else 2)
            yield name, sorted(members)


def make_units(rows, public, gold, aliases, raw):
    """Units are lists of (matrix row, protocol label ID), grouped before scoring."""
    cells, pairs = defaultdict(list), defaultdict(lambda: defaultdict(list))
    clean = {r['parent']: i for i,r in enumerate(rows) if r['kind']=='clean'}
    reverse = protocol_members(aliases)
    sample = set(json.loads((S3/'blind/sample.json').read_bytes())['ids'])
    for i, r in enumerate(rows):
        uid = r['parent']
        p = public[uid]
        b, sub = p['benchmark'], p['subset']
        unit = [(i, uid)]
        def add(name):
            cells[name].append(unit)
        if r['kind']!='clean':
            prefix = '3D300' if uid in sample else 'Body556'
            key = prefix+'/'+r['kind']
            add(key)
            if r['proposal'] != rows[clean[uid]]['proposal']:
                add(key+'/changed')
            if prefix=='3D300':
                assert r['proposal_changed'] == (r['proposal']!=rows[clean[uid]]['proposal'])
            continue
        if uid in sample:
            add('3D300/clean')
        if b.startswith('P5'):
            for orig in [uid, *reverse[uid]]:
                proto = public[orig]['benchmark']
                member = [(i, orig)]
                cells[proto].append(member)
                cells[proto+'/'+sub].append(member)
                assert gold[orig]['evidence_verified'] is False
                if gold[orig]['pair_id'] is not None:
                    pairs[proto+'/Pair'][gold[orig]['pair_id']].append(member[0])
                if proto==BASES[-1]:
                    cells['Micro9096'].append(member)
            add('Micro9349')
            if sub=='body':
                add('Pose/P5-Body-unique')
            continue
        if (b, sub)!=('MirrorQA','dev'):
            add('Micro9349')
            add('Micro9096')
        if b=='MirrorQA':
            add(b+'/'+sub)
            if sub=='dev':
                add('Body556/clean')
            else:
                add('Pose/MirrorQA-test')
                add(b+'/'+sub+('/Human-2' if len(p['options'])==2 else '/Animal-4'))
            continue
        add(b)
        add(b+'/'+sub)
        if b=='3DSRBench':
            source = gold[uid]['source']
            add(b+('/COCO' if source=='3DSRBench' else '/HSSD'))
            pairs[b+'/FlipEval'][source+'/'+gold[uid]['flip_pair_id']].append((i, uid))
            if raw[uid]['frame']=='F_ALLO' and raw[uid]['ref_category'] in ('human','person','animal'):
                add('Pose/3DSRBench')
        elif b=='CV-Bench':
            cut = 'multi_instance_ambiguous' if 'multi_instance_ambiguous' in r['flags'] else 'single_instance_grounded'
            if cut=='single_instance_grounded' and r['proposal'] is not None:
                add(b+'/grounded575')
            add(b+'/'+cut)
            add(b+'/'+sub+'/'+cut)
            if sub=='Relation':
                add(b+'/'+sub+'/'+gold[uid]['source'])
        elif b=='COMFORT':
            pairs[b+'/Trajectory12'][(gold[uid]['trajectory'], sub)].append((i, uid))
    for name, members in complete_units(pairs, public, gold):
        cells[name].append(members)
    expected = dict(zip(BASES, [2163,3120,1849,400,1107,457]))
    expected.update({'Micro9349':9349,'Micro9096':9096,'3DSRBench/FlipEval':1072,
                     'COMFORT/Trajectory12':260,'P5-312/Pair':312,'P5-CrossConsensus/Pair':121})
    for key, n in expected.items():
        if len(cells[key])!=n:
            raise ValueError((key,len(cells[key]),n))
    return cells


def predictions(model, rows, raw):
    archives = [np.load(S3/'policies'/model/str(seed)/'blind.npz') for seed in SEEDS]
    try:
        a = {m:np.stack([z[m] for z in archives]) for m in METHODS}
        for z in archives:
            np.testing.assert_array_equal(z[BAL][:,0], z[BAL+'-NoEarlyExit'][:,0])
    finally:
        for z in archives:
            z.close()
    ok = np.array([r['proposal'] is not None and not INVALID.intersection(r['flags']) for r in rows])
    a[GATE] = np.where(ok[None,:,None], a[DUAL], a[DIRECT])
    a[RAW] = a[GEO].copy()
    a[RAW][:,:,0] = [raw.get(r['parent'],{}).get('raw') if raw.get(r['parent'],{}).get('raw') is not None else -1 for r in rows]
    return a


def score(units, a, gold, public, key):
    i = np.array([[j for j,_ in unit] for unit in units])
    y = np.array([[gold[u]['answer_index'] for _,u in unit] for unit in units])
    groups = [public[unit[0][1]]['source_group'] for unit in units]
    methods = METHODS+[GATE]+([RAW] if key.startswith('Pose/') else [])
    hits, cells = {}, {}
    for m in methods:
        x = a[m][:,i]
        hit = x[...,0]==y
        h = hits[m] = all_correct(hit)
        c = cells[m] = stats(h)
        actions = x[...,1]
        saved = int(x[...,2].sum())
        selected = int((actions==2).sum())
        c.update(actions=np.bincount(actions.ravel(),minlength=3).tolist(), saved=saved,
                 saved_per_question=saved/actions.size,saved_per_tier2=saved/selected if selected else None,
                 mean_cost=float(x[...,3].mean()/100))
        if key=='COMFORT/Trajectory12':
            c.update(trajectory_mean_accuracy=float(hit.mean()), mean_within_trajectory_angle_variance=float(hit.var(-1).mean()))
    comparison = list(dict.fromkeys(PAIRS+[(m,b) for m in methods for b in (DIRECT,DET) if m!=b]+
                                    ([(GEO,RAW)] if RAW in methods else [])))
    changes = [hits[l].astype(int)-hits[r] for l,r in comparison]
    intervals = ci_matrix(np.stack([d.mean(0) for d in changes],axis=1),groups)
    diff = {}
    for (l,r), d, ci in zip(comparison, changes, intervals):
        diff[l+' vs '+r] = dict(delta=float(d.mean()),ci=ci.tolist(),helped=int((d>0).sum()),harmed=int((d<0).sum()),net=int(d.sum()))
    return dict(methods=cells, differences=diff)
def macro_summary(cells, a, gold, public):
    """Equal benchmark weights, with synchronized source multiplicities across benchmarks."""
    all_groups = sorted({public[u]['source_group'] for b in BASES for [(i,u)] in cells[b]})
    index = {g:i for i,g in enumerate(all_groups)}
    methods = METHODS+[GATE]
    sums = np.zeros((len(all_groups),len(BASES),len(methods)+1))
    seed_rates = []
    for j,b in enumerate(BASES):
        units = cells[b]
        rows = [i for [(i,u)] in units]
        truth = [gold[u]['answer_index'] for [(i,u)] in units]
        groups = [index[public[u]['source_group']] for [(i,u)] in units]
        hits = np.array([a[m][:,rows,0]==truth for m in methods])
        np.add.at(sums[:,j,:-1],groups,hits.mean(axis=1).T)
        np.add.at(sums[:,j,-1],groups,1)
        seed_rates.append(hits.mean(axis=-1))
    rates = np.mean(seed_rates,axis=0)
    rng = np.random.default_rng(20260920)
    sampled = []
    n = len(all_groups)
    for _ in range(40):
        groups = rng.integers(n,size=(50,n))
        w = np.bincount((groups+np.arange(50)[:,None]*n).ravel(),minlength=50*n).reshape(50,n)
        v = (w@sums.reshape(n,-1)).reshape(50,len(BASES),-1)
        sampled.extend((v[:,:,:-1]/v[:,:,-1:]).mean(1))
    sampled = np.array(sampled)
    diffs = {}
    for l,r in PAIRS:
        i,j = methods.index(l),methods.index(r)
        diffs[l+' vs '+r] = dict(delta=float((rates[i]-rates[j]).mean()),
                                   ci=np.percentile(sampled[:,i]-sampled[:,j],[2.5,97.5]).tolist())
    return dict(methods={m:dict(accuracy=float(v.mean()), per_seed=v.tolist(),sd=float(v.std(ddof=1)))
                         for m,v in zip(methods,rates)}, differences=diffs)


def error_counts(units, rows, a, gold, raw):
    bins = defaultdict(list)
    for [(i,u)] in units:
        r = rows[i]
        heading = r['relation'] in ('REL_LR','REL_VIS','REL_FACING') and raw[u]['raw']!=raw[u]['fused']
        bins[error_bucket(r['flags'],r['margin'],heading)].append((i,u))
    result = {}
    for name, members in bins.items():
        ix,y = zip(*[(i,gold[u]['answer_index']) for i,u in members])
        baseline = a[DET][:,ix,0]!=y
        out = {}
        for m in (DET,DUAL,HIGH,BAL):
            wrong = a[m][:,ix,0]!=y
            old = int(baseline.sum())
            left = int((baseline & wrong).sum())
            out[m] = dict(sympl_wrong=old,remaining=left,new_errors=int((~baseline & wrong).sum()),
                          errors=int(wrong.sum()),reduction_on_original_errors=1-left/old if old else None,
                          net_reduction=1-float(wrong.sum())/old if old else None)
        result[name] = dict(n=len(ix),methods=out)
    return result


def fault_difference(units, a, clean, gold, public):
    ix, base, y, groups = zip(*[(i,clean[u],gold[u]['answer_index'],public[u]['source_group']) for [(i,u)] in units])
    delta = np.stack([(a[m][:,ix,0]==y).astype(int)-(a[m][:,base,0]==y) for m in METHODS])
    intervals = ci_matrix(delta.mean(axis=1).T,groups)
    return {m:dict(delta=float(d.mean()),ci=ci.tolist()) for m,d,ci in zip(METHODS,delta,intervals)}


def select_cases(cells, rows, a, public, gold):
    layout = json.loads((S1/'layouts.json').read_bytes())
    cases = []
    def append(label,i,u):
        r = rows[i]
        uid = r['parent']
        fault = 'det' in r
        cases.append(dict(slice=label, id=r['id'], label_id=u, parent=uid,
            assets=[dict(path=str(ASSETS/t['image']),sha256=t['image_sha256']) for t in r['assets']],
            canvas=str(S3/r['canvas'] if fault else S1/layout[uid]['UP-SymPL']['path']),
            det_canvas=str(S3/r['det'] if fault else S1/layout[uid]['SymPL-Det']['path']),
            canvas_sha256=r['canvas_sha256'] if fault else layout[uid]['UP-SymPL']['sha256'],
            det_sha256=r['det_sha256'] if fault else layout[uid]['SymPL-Det']['sha256'],
            question=r['question'], options=r['options'], gold=gold[u]['answer_index'],
            m_proj=r['margin'], flags=r['flags'],proposal=r['proposal'],
            evidence_verified=gold[u].get('evidence_verified'), model=MODELS[1],selection_seed=SEEDS[0],seeds=SEEDS,
            methods={m:dict(prediction=a[m][:,i,0].tolist(), action=a[m][:,i,1].tolist(),
                            early_exit=a[m][:,i,2].tolist()) for m in METHODS}))
    keys = ['3DSRBench/'+s for s in ['orientation_on_the_left','orientation_in_front_of','multi_object_facing']]
    keys += ['COMFORT/intrinsic','COMFORT/addressee','CV-Bench/multi_instance_ambiguous',
             'CV-Bench/Depth/single_instance_grounded','BLINK/Multi-view_Reasoning','BLINK/Relative_Depth']
    for key in keys:
        candidates = sorted(cells[key],key=lambda unit:unit[0][1])
        def rank(unit):
            [(i,u)] = unit
            return int(a[DET][0,i,0]!=gold[u]['answer_index'])+int(a[BAL][0,i,0]==gold[u]['answer_index'])
        if key=='CV-Bench/multi_instance_ambiguous':
            candidates = [v for v in candidates if 'red' in rows[v[0][0]]['question'].lower() and 'blue' in rows[v[0][0]]['question'].lower()]
        [(i,u)] = max(candidates,key=rank)
        append(key,i,u)
    pair = max(cells['P5-CrossConsensus/Pair'],key=lambda unit:sum(
        int(a[BAL][0,i,0]==gold[u]['answer_index'])+int(a[DET][0,i,0]!=gold[u]['answer_index']) for i,u in unit))
    for i,u in pair:
        append('P5-CrossConsensus/Pair',i,u)
    for success in (True,False):
        matches = []
        for [(i,u)] in cells['3D300/azimuth_180/changed']:
            y = gold[u]['answer_index']
            if success:
                ok = rows[i]['proposal']!=y and a[BAL][0,i,0]==y and a[BAL][0,i,1]==2 and a[BAL][0,i,2]==0
            else:
                ok = a[BAL][0,i,0]!=y
            if ok:
                matches.append((i,u))
        for i,u in sorted(matches,key=lambda t:t[1])[:2]:
            append('azimuth_180/'+('veto_success' if success else 'failure'),i,u)
    for case in cases:
        for asset in case['assets']:
            verify(Path(asset['path']),asset['sha256'])
        verify(Path(case['canvas']),case['canvas_sha256'])
        verify(Path(case['det_canvas']),case['det_sha256'])
    return cases


def evaluate(run):
    raw = json.loads((run/'raw_geometry.json').read_bytes())
    public,gold = load_sources()
    rows = json.loads((S2/'eval.json').read_bytes())+json.loads((S3/'blind/faults.json').read_bytes())
    assert [r['id'] for r in rows]==json.loads((S3/'blind/order.json').read_bytes())
    aliases = json.loads((ROOT/'reports/v3_s1_up_sympl/protocol_eval_v3.json').read_bytes())['p5_aliases']
    cells = make_units(rows,public,gold,aliases,raw)
    clean = {r['parent']:i for i,r in enumerate(rows) if r['kind']=='clean'}
    result = {}
    for model in MODELS:
        a = predictions(model,rows,raw)
        tables = {}
        for key,units in cells.items():
            tables[key] = score(units,a,gold,public,key)
            if key.startswith(('3D300/','Body556/')):
                tables[key]['vs_same_questions_clean'] = fault_difference(units,a,clean,gold,public)
        result[model] = dict(cells=tables,macro=macro_summary(cells,a,gold,public),
                             error_buckets=error_counts(cells['3DSRBench'],rows,a,gold,raw))
        if model==MODELS[1]:
            cases = select_cases(cells,rows,a,public,gold)
    REPORT.mkdir(exist_ok=True)
    write(REPORT/'qualitative_cases.json',cases)
    write(REPORT/'metrics.json',result)
    write(run/'unit_index.json',cells)


def supplementary(run):
    """Audit S1 antipodal corrections and export additional evidence for Tables 2–5."""
    from concurrent.futures import ThreadPoolExecutor
    import math
    from v3_s2_build_corpus import Inputs
    public,gold = load_sources()
    rows = json.loads((S2/'eval.json').read_bytes())+json.loads((S3/'blind/faults.json').read_bytes())
    aliases = json.loads((ROOT/'reports/v3_s1_up_sympl/protocol_eval_v3.json').read_bytes())['p5_aliases']
    raw = json.loads((run/'raw_geometry.json').read_bytes())
    units = make_units(rows,public,gold,aliases,raw)
    inp = Inputs()
    def antipodal(u):
        cache = inp.geometry(public[u])
        loc = cache['legacy'].get(u)
        idx = None
        if loc and loc['scores']:
            cand = loc['candidates'][int(np.argmax(loc['scores']))]
            idx = loc['owners'][cand['owner_index']]
        elif not loc:
            refs = cache['detections'].get(raw[u]['ref'],[])
            if refs:
                idx = refs[0]
        if idx is None:
            return False
        obj = cache['objects'][idx]
        signs = []
        for joint in ('shoulder','hip'):
            left,right = [obj.get('joints',{}).get(s+'_'+joint,{}) for s in ('left','right')]
            if all('x' in j and 'score' in j and 'z' in j for j in (left,right)):
                dx = left['x']-right['x']
                if min(left['score'],right['score'])>=.75 and abs(dx)>=.08:
                    signs.append(np.sign(dx))
        oa = obj['oa']
        return bool(obj.get('category') in ('animal','human') and signs and len(set(signs))==1
                    and oa['kappa_oa']*math.cos(oa['mu_oa'] or 0)*signs[0]<0)
    with ThreadPoolExecutor(max_workers=6) as pool:
        flip = dict(zip(raw,pool.map(antipodal,raw)))
    write(run/'antipodal_branch.json',flip)
    out = dict(p5_aliases=len(aliases), p5_alias_gold_disagreements=sum(
        gold[u]['answer_index']!=gold[rep]['answer_index'] for u,rep in aliases.items()),
        cv_nonambiguous_missing=len(units['CV-Bench/single_instance_grounded'])-len(units['CV-Bench/grounded575']), evidence_verified=False,models={})
    for model in MODELS:
        a = predictions(model,rows,raw)
        pose = {}
        for key in ('Pose/3DSRBench','Pose/MirrorQA-test','Pose/P5-Body-unique','P5-312/body','P5-CrossConsensus/body'):
            members = units[key]
            for flag in (False,True):
                part = [unit for unit in members if not flag or flip[rows[unit[0][0]]['parent']]]
                ix = [i for [(i,u)] in part]
                truth = [gold[u]['answer_index'] for [(i,u)] in part]
                d = (a[GEO][0,ix,0]==truth).astype(int)-(a[RAW][0,ix,0]==truth)
                pose[key+('/antipodal' if flag else '/all')] = dict(n=len(ix),
                    raw_correct=int((a[RAW][0,ix,0]==truth).sum()), fused_correct=int((a[GEO][0,ix,0]==truth).sum()),
                    helped=int((d>0).sum()),harmed=int((d<0).sum()),net=int(d.sum()),
                    ci=ci_matrix(d[:,None],[public[u]['source_group'] for [(i,u)] in part])[0].tolist() if ix else None)
        angles = defaultdict(list)
        for [(i,u)] in units['COMFORT']:
            angles[gold[u]['rotation_deg']%360].append((i,u))
        angle_stats = {}
        for m in METHODS:
            rates = []
            for angle in sorted(angles):
                ix,y = zip(*[(i,gold[u]['answer_index']) for i,u in angles[angle]])
                rates.append((a[m][:,ix,0]==y).mean(axis=1))
            angle_stats[m] = dict(angles=sorted(angles), per_angle_accuracy=np.mean(rates,axis=1).tolist(),
                                  variance_of_12_angle_accuracies=float(np.var(rates,axis=0).mean()))
        fault_acc_ci = {}
        for key,us in units.items():
            if key.startswith(('3D300/','Body556/')):
                ix,y,groups = zip(*[(i,gold[u]['answer_index'],public[u]['source_group']) for [(i,u)] in us])
                ci = ci_matrix(np.array([(a[m][:,ix,0]==y).mean(0) for m in METHODS]).T,groups)
                fault_acc_ci[key] = dict(zip(METHODS,ci.tolist()))
        out['models'][model] = dict(pose=pose, angle=angle_stats, fault_accuracy_intervals=fault_acc_ci)
    write(REPORT/'supplement.json',out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument('--preflight', action='store_true')
    commands.add_argument('--prepare', type=Path)
    commands.add_argument('--score', type=Path)
    commands.add_argument('--supplement', type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.supplement:
        supplementary(args.supplement)
    elif args.score:
        evaluate(args.score)
    else:
        print('Verified file counts:', [len(s['files']) for s in preflight()[1:]])
