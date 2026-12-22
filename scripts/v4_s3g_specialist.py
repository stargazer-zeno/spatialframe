"""Compare one sealed specialist dataset to its fixed S3c or S3d baseline.

Usage: S3A S3C S3D INFERENCE STRICT_SCORES NEW_OUTPUT. Recheck observations,
rotations and bindings before gold. Keep strict and S3f displayed-line scores
separate. Outputs contain semantic indices and counts only, no generations.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

from v4_s3_assets import sha
from v4_s3_population import EXPECTED, checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3_score import SEED
from v4_s3c_score import verify, answer, validate
from v4_s3d_body_score import check
from v4_s3d_direct import load_jobs
from v4_s3d_direct_score import provenance, extract, stats
from v4_s3d_scene_score import read_decisions
from v4_s3d_verify import records, verify as verify_run
from v4_s3f_compare import difference, times
from v4_s3f_hssd import sensitivity

PLAN = '01b06edb26db16ed11b74650bedf9e92e926299454678f86e0839e47fba04142'
PINS = {
    'v4_s3c_geometry':'3286c4c897522536be2b458f545b11891a7a9606a9d0e89cf821c3743f6ed82f',
    'v4_s3d_fullscope/scene':'4ebb71a1aed4abbfea43f03259d496386a000f06aa314c9002480130aa5f17ee',
    'v4_s3d_fullscope/body':'e1cafaa088d1ce30922b7ba27822605f7698b7a9d515e5b3ad8e2b52f4080b84'}
NATURAL = ('BLINK','CV-Bench')


def audit(path):
    doc = json.loads(checked(Path('reports')/path/'audit.json', PINS[path]))
    if doc['scope'] != SCOPE_SHA or doc['evidence_verified'] is not False:
        raise ValueError('scope mismatch')
    return doc


def geometry(ds, scope, s3c, s3d, index, questions, ids):
    if ds in NATURAL or ds == 'COMFORT':
        tag = 'natural' if ds in NATURAL else 'main'
        ref = audit('v4_s3c_geometry')['inputs'][tag]
        if sha(s3c/tag/'seal.json') != ref['sha256']:
            raise ValueError('wrong S3c inputs')
        expected = [i for i,r in index.items() if r['dataset'] in
                    (NATURAL if tag=='natural' else ('COMFORT',))]
        raw, _, _ = verify(s3c/tag, expected)
        if ds in NATURAL:
            return {i:answer(questions[i],raw['predictions.json'][i]['answer']) for i in ids}, 'answer'
        pred, _, _ = validate(index, questions, raw)
        return {i:pred[i]['continuous'] for i in ids}, 'continuous'
    if ds == 'MirrorQA':
        doc = audit('v4_s3d_fullscope/body')
        pose = verify_run(s3d/'pose', ['pose.jsonl'])
        patch = verify_run(s3d/'patch', ['patch.jsonl','batches.json'])
        if (pose!=doc['pose'] or patch!=doc['patch'] or patch['protocol']['pose']!=pose['sha256']):
            raise ValueError('wrong body inputs')
        obs = records(s3d/'pose/pose.jsonl', ids)
        out = records(s3d/'patch/patch.jsonl', ids)
        return {i:check(questions[i],obs[i],out[i])[1]['native']['hybrid'] for i in ids}, 'hybrid'
    if ds in ('3DSRBench','HSSD'):
        doc = audit('v4_s3d_fullscope/scene')
        pred, _, sources = read_decisions(scope,s3d,questions)
        if sources != doc['runs']:
            raise ValueError('wrong scene inputs')
        return {i:pred[i]['joint'] for i in ids}, 'joint'
    raise ValueError(ds)


def rotations(values, target):
    if not values:
        raise ValueError('empty sequence')
    if min(values) < 0:
        return 'invalid'
    if len(set(values)) > 1:
        return 'changed'
    return 'correct' if values[0]==target else 'stable_wrong'


def summarize(ids, index, geom, answers, gold):
    counts = stats(ids,answers,gold,False)
    patterns = Counter(rotations(answers[i],gold[i]) for i in ids)
    if (counts['consistent']!=patterns['correct']+patterns['stable_wrong'] or
            counts['circular_correct']!=patterns['correct']):
        raise ValueError('rotation counts')
    native = {i:dict(geometry=geom[i],direct=answers[i][0]) for i in ids}
    cmp = difference(ids, index, native, gold, 'geometry', 'direct')
    events = cmp['events']
    shared = events['fix']-events['break']
    coverage = events['added_correct']-events['lost_correct']
    correct = sum(geom[i]==gold[i] for i in ids)
    if shared+coverage != correct-counts['correct']:
        raise ValueError('incorrect decomposition')
    return dict(groups=len({index[i]['group'] for i in ids}), geometry_correct=correct,
                geometry_available=sum(geom[i]>=0 for i in ids), direct=counts,
                rotation_patterns=patterns, geometry_minus_direct=cmp,
                net_correct=dict(shared=shared,coverage=coverage))


def batch_cost(rows, batch):
    seconds = []
    for j in range(0,len(rows),batch):
        chunk = rows[j:j+batch]
        if any(x['batch_start']!=j or x['batch_seconds']!=chunk[0]['batch_seconds'] for x in chunk):
            raise ValueError('inconsistent batch')
        seconds.append(chunk[0]['batch_seconds'])
    return times(seconds)


def evaluate(scope,s3c,s3d,model,scores,out):
    checked(Path('reports/v4_s3g_specialist/protocol.md'),PLAN)
    protocol, seal = provenance(model)
    ds = protocol['dataset']
    receipt = json.loads((scores/'audit.json').read_bytes())
    if (protocol['native'] or receipt['run']!=sha(model/'seal.json') or receipt['protocol']!=protocol
            or receipt['scorer']!=sha(Path('scripts/v4_s3d_direct_score.py'))):
        raise ValueError('full rotations and matching score required')
    index, questions = (inputs(scope,k) for k in ('index.json','questions.json'))
    jobs = load_jobs(scope,s3d/'direct',ds,False)
    rows = list(map(json.loads,checked(model/'replies.jsonl',seal['replies']).splitlines()))
    strict = extract(rows,jobs,questions)
    ids = sorted(i for i,v in index.items() if v['dataset']==ds)
    if (len(ids)!=EXPECTED[ds] or sorted(strict)!=ids or len(rows)!=protocol['n'] or
            any(len(strict[i])!=len(questions[i]['options']) for i in ids) or
            strict!=json.loads(checked(scores/'decisions.json',receipt['semantic_indices']))):
        raise ValueError('coverage or decoding drift')
    extra, formats = sensitivity(rows,questions,strict)
    baseline,method = geometry(ds,scope,s3c,s3d,index,questions,ids)
    timing = batch_cost(rows,protocol['batch'])
    gold = inputs(scope,'gold.json')
    summary = json.loads(checked(scores/'summary.json',receipt['summary']))
    results = {}
    for name,subset in [('full',ids),('clean',[i for i in ids if not index[i]['train_overlap']])]:
        if not subset:
            continue
        tables = {k:summarize(subset,index,baseline,values,gold)
                  for k,values in [('strict',strict),('displayed',extra)]}
        if tables['strict']['direct']!=summary[name]:
            raise ValueError('strict summary mismatch')
        results[name] = tables
    out.mkdir(parents=True)
    data = {i:[baseline[i],strict[i],extra[i]] for i in ids}
    packed = out/'predictions.json.gz'
    packed.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    if json.loads(gzip.decompress(packed.read_bytes())) != data:
        raise ValueError('compressed record')
    result = write(out/'comparison.json',dict(dataset=ds,geometry=method,results=results,formats=formats,
           official_rotations=ds in ('3DSRBench','HSSD'),batch_seconds=timing,
           generated_tokens=times([r['tokens'] for r in rows]),at_cap=sum(r['tokens']==512 for r in rows)))
    print(write(out/'audit.json',dict(receipt=receipt,seal=seal,scope=SCOPE_SHA,protocol=PLAN,
          comparison=result,predictions=sha(packed),columns=['geometry','strict','displayed'],
          geometry_audits=PINS,source={p:sha(Path('scripts')/p) for p in (
               'v4_s3g_specialist.py','v4_s3f_compare.py','v4_s3f_hssd.py','v4_s3_score.py')},
          bootstrap=dict(draws=10000,seed=SEED),evidence_verified=False)))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
