"""Replay human policies, audit split separation and estimate paired differences.

Run from the checkout with the completed policy run directory as the only argument.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from native_human_pose_policy import TRAIN, VAL, answer, rows


def keyed(path):
    data = rows(path)
    index = {r['id']:r for r in data}
    assert len(index) == len(data)
    return index


def audit(run):
    release = Path('reports/native_rl_improvement_v1/domain')
    data = Path('data/annotations/native_official_v3')
    human = keyed(run/'predictions.jsonl')
    gold = keyed(data/'val_gold.jsonl')
    source = {r['id']:r for r in rows(data/'sources.jsonl') if r['split']=='val'}
    official = keyed(Path('data/annotations/native_final_review_v2/sources.jsonl'))
    for field in ('source_group','image_sha256'):
        assert not {r[field] for r in official.values()} & {r[field] for r in source.values()}
    previous = keyed(release/'replay_human.jsonl')
    assert set(human)==set(previous)=={k for k,v in gold.items() if v['family']=='human2'}
    init_views = keyed(TRAIN/'val_views.jsonl')
    packet = keyed(VAL/'packet.jsonl')
    heads = json.loads((run/'heads.json').read_text())
    baseline = keyed(Path('reports/native_tool_val_v1/paired.jsonl'))
    delta = defaultdict(list)
    grouped = defaultdict(Counter)
    fixes = Counter()
    correct = Counter()
    hashes = {}
    for key,item in human.items():
        view = init_views[key]
        tool = {}
        if view['used']:
            path = VAL/'results'/(key+'.json')
            hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            observation = json.loads(path.read_bytes())['observation']
            assert observation['status']=='ok' and observation['input_identity']['question']==view['question']
            tool = observation.get('tool') or {}
            assert not tool.get('is_gold',False)
        got = {name:answer(w,view,packet[key],tool) for name,w in heads.items()}
        assert got=={m:item['predictions'][m] for m in heads}
        got['Init'] = previous[key]['prediction']
        assert got['Init']==item['predictions']['Init']
        got['D'] = baseline[key]['direct']
        got['RL_no_pose_at_inference'] = answer(heads['RL'],view,packet[key],{})
        flags = {m:int(p==gold[key]['answer']) for m,p in got.items()}
        flags['total']=1
        correct.update(flags)
        group = 'pose' if any(item['features'][2:]) else 'other'
        grouped[group].update(flags)
        grouped[gold[key]['answer']].update(flags)
        diff = flags['RL']-flags['Init']
        fixes[['broken','same','fixed'][diff+1]] += 1
        delta[source[key]['source_group']].append([diff,flags['RL']-flags['CE']])
    groups = list(delta.values())
    sums = np.array([np.sum(g,axis=0) for g in groups])
    sizes = np.array(list(map(len,groups)))
    rng = np.random.default_rng(20260920)
    idx = rng.integers(0,len(groups),(2000,len(groups)))
    intervals = np.quantile(sums[idx].sum(axis=1)/sizes[idx].sum(axis=1)[:,None],[.025,.975],axis=0).T.tolist()
    full = {}
    for path in sorted(release.glob('replay_animal_*.jsonl')):
        animal = keyed(path)
        assert not animal.keys() & human.keys() and animal.keys() | human.keys()==gold.keys()
        full[path.stem] = correct['RL']+sum(v['prediction']==gold[k]['answer'] for k,v in animal.items())
    results = dict(correct=correct,grouped=grouped,changes=fixes,paired_ci95=dict(RL_Init=intervals[0],RL_CE=intervals[1]),combined=full,groups=len(groups))
    (run/'audit.json').write_text(json.dumps(results,indent=2))
    (run/'geometry_hashes.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps(results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    audit(parser.parse_args().run)
