"""Seal blind P5 endpoint and routing predictions before reference labels are opened.

Usage: RUN. Checks addresses and hashes of public evidence, cyclic scores, and
frozen train-derived policies. All predicted indices refer to the original order.
"""
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
from mirrorframe.io import sha256
from paper_p1_metrics import exact_option_slot
from paper_p3a_policy import neighbors, utilities, action
from paper_p4_chain import arm_answers, gate
from paper_p5_final_run import COLLECTION, ROOT, bound_inputs
from paper_p5_sources import load, rows, store


def verified_rows(folder):
    path = folder/'scores.jsonl'
    if sha256(path)!=load(folder/'seal.json')['rows']:
        raise ValueError(str(path))
    return rows(path)


def api_predictions(run, corpus):
    folder = run/'direct'
    hashes = load(folder/'seal.json')['receipts']
    answers = {}
    for frame,items in corpus.items():
        for item in items:
            key = item['id']
            strict, exact = [], []
            for shift in range(len(item['options'])):
                rel = f'{frame}/{key}/{shift}.json'
                if sha256(folder/rel)!=hashes[rel]:
                    raise ValueError(rel)
                receipt = load(folder/rel)
                order = receipt['order']
                if order!=[(i+shift)%len(order) for i in range(len(item['options']))] or receipt['id']!=key:
                    raise ValueError('invalid rotation')
                text = receipt['attempts'][-1].get('text','')
                match = re.fullmatch(r'\s*([A-D])[.。]?\s*',text,re.I)
                slot = 'ABCD'.index(match[1].upper()) if match else -1
                second = exact_option_slot(dict(slot=slot,text=text,order=order),item['options'])
                strict.append(order[slot] if 0<=slot<len(order) else -1)
                exact.append(order[second] if second>=0 else -1)
            answers[key] = {'Gemini Direct':strict,'Gemini exact option':exact}
    return answers


def predict(run):
    _,corpus = bound_inputs()
    plan = load(COLLECTION/'method_freeze.json')
    for f,h in plan['assets'].items():
        if sha256(Path(f))!=h:
            raise ValueError(f)
    if sha256(run/'items.json')!=load(run/'view_binding.json')['items'] or sha256(run/'evidence.json')!=load(run/'evidence_seal.json')['rows']:
        raise ValueError('changed observed inputs')
    items = load(run/'items.json')
    evidence = {r['id']:r for r in load(run/'evidence.json')}
    api = api_predictions(run,corpus)
    if set(api)!=set(evidence) or set(api)!={r['id'] for r in items}:
        raise ValueError('blind denominator')
    manifests = {}
    for size in ('4B','9B'):
        routing = plan['routes'][size]
        cutoff = set(routing['picks'].values()) | set(routing['same_lambda_ce'].values())
        for block in routing['rate_matched'].values():
            cutoff.update(block.values())
        if size=='4B':
            folder = ROOT/'reports/paper_p3a_routing'
            with gzip.open(folder/'policy_bank.json.gz') as f:
                banks = json.load(f)
            configs = load(folder/'protocol.json')['configs']
        else:
            folder, = [Path(p).parent for p in plan['assets'] if p.endswith('/heads/bank.json')]
            banks = load(folder/'bank.json')
            configs = load(folder/'routing.json')['configs']
        base = verified_rows(run/'raw'/size/'base')
        for seed in map(str,plan['sft_seeds']):
            suffix = f'/{seed}/policy.json' if size=='4B' else f'/heads/{seed}.json'
            policy_path, = [Path(p) for p in plan['assets'] if p.endswith(suffix)]
            policy = gate.Policy.from_dict(load(policy_path))
            raw = verified_rows(run/'raw'/size/seed)
            views = verified_rows(run/'views'/size/seed)
            query, result = [], []
            for it,orig,view,b in zip(items,raw,views,base,strict=True):
                key = it['id']
                if any(record['id']!=key for record in (orig,view,b)):
                    raise ValueError('question order mismatch')
                scores = dict(raw=orig['scores'],**view['scores'])
                answers,request,features = arm_answers(it,dict(scores=scores),policy,evidence[key])
                answers.update(api[key])
                answers['Base'] = [(i+int(np.argmax(z)))%len(z) for i,z in enumerate(b['scores'])]
                direct = gate.rotations(orig['scores'])
                visual = gate.predict_one(policy,direct,lambda:None,raw_choice=answers['SFT-Cyclic'][0])
                result.append(dict(id=key,predictions=answers,init_call=bool(request),
                                   visual_call=bool(visual.request),actions={}))
                query.append([it['question'],it['options'],features])
            bank,cfg = banks[seed],configs[seed]
            ix,sim = neighbors(bank['features'],query)
            u = utilities(ix,sim,np.array(bank['gains']),cfg['k'])
            x = np.array([q[2] for q in query])
            for name in sorted(cutoff):
                actions = action(cfg['points'][name],u,x)
                for row,call in zip(result,actions,strict=True):
                    row['actions'][name] = bool(call)
                    row['predictions'][name] = row['predictions']['Always-Call' if call else 'SFT-Cyclic']
            path = run/'blind'/size/(seed+'.json')
            store(path,result)
            manifests[str(path.relative_to(run))] = sha256(path)
    store(run/'blind/seal.json',dict(files=manifests,worker=sha256(Path(__file__)),release=sha256(run/'protocol.json')))


if __name__=='__main__':
    predict(Path(sys.argv[1]).resolve())
