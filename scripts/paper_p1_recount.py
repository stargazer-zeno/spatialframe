"""Independently audit P1 TSV/metrics against blind receipts and benchmark gold.

Usage: paper_p1_recount.py RUN REPORT. Independent implementation of original
and all-rotation correctness, paired transition counts and source bootstrap CIs.
"""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

SEEDS=(20261125,20261126,20261127)
API={'Gemini-3.8-flash':'api','GPT-4.1':'gpt-4.1','Qwen3.5-9B':'9B'}


def load(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text):
    return ' '.join(text.strip().casefold().split()).rstrip('.。')


def endpoint_answers(row,receipt,extended):
    original=row['options'];n=len(original);answers=[]
    for shift,trace in enumerate(receipt['results']):
        assert trace['shift']==shift and len(trace['order'])==n
        order=[(shift+i)%n for i in range(n)]
        assert order==trace['order']
        if 'scores' in trace:
            slot=max(range(n),key=trace['scores'].__getitem__)
        else:
            response=trace['text'].strip().upper()
            bare=response[:-1] if response.endswith(('.','。')) else response
            slot='ABCD'[:n].find(bare) if len(bare)==1 else -1
            if slot==-1 and extended:
                opts=[normalized(chr(65+i)+original[j][1:]) for i,j in enumerate(order)]
                raw=normalized(trace['text'])
                slot=opts.index(raw) if raw in opts else -1
        answers.append(order[slot] if slot>=0 else -1)
    assert len(answers)==n
    return answers


def audit(run,report):
    archive=load(report/'metrics.json')
    with (report/'questions.tsv').open() as stream: tsv=list(csv.DictReader(stream,delimiter='\t'))
    details={}
    for split,den in [('dev',556),('test',1107)]:
        gold={r['id']:r for r in map(json.loads,(Path('data/annotations/native_official_v3')/
               (('val' if split=='dev' else 'test')+'_gold.jsonl')).read_text().splitlines())}
        inputs=load(run/(split+'.json'));assert len(gold)==len(inputs)==den
        byid={r['id']:r for r in inputs}
        group_src=Path('/root/nas/spatialframe_tasks/native-joint-evidence-v1/artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91')
        groups={r['id']:r['source_group'] for r in load(group_src/(split+'.json'))}
        s=archive[split];arms=list(s['arms']);assert len(set(arms))==len(arms)
        entries=[r for r in tsv if r['split']==split]
        lookup={(r['arm'],int(r['seed']),r['id']):r for r in entries}
        assert len(entries)==len(lookup)==len(arms)*len(SEEDS)*den
        keys=[r['id'] for r in inputs]
        unique,index=np.unique([groups[k] for k in keys],return_inverse=True)
        weights=np.random.default_rng(20260920).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
        sample_n=weights @ np.bincount(index)
        # Per-question repetition weights let us apply the paired resample directly to
        # reconstructed correctness arrays without using the primary scorer's group-sum path.
        multiplicity=weights[:,index].astype(np.float64)
        def interval(values):
            trials=(multiplicity @ values.mean(axis=0))/sample_n
            return np.percentile(trials,[2.5,97.5])
        scores={a:np.zeros((2,len(SEEDS),den),dtype=np.int8) for a in arms}
        common={}
        for j,k in enumerate(keys):
            for a,b in API.items():
                receipt=load(run/b/split/(k+'.json'))
                common[k,a]=endpoint_answers(byid[k],receipt,False)
                if b!='9B': common[k,a+' (exact option)']=endpoint_answers(byid[k],receipt,True)
        for seed_index,seed in enumerate(SEEDS):
            sealed={r['id']:r for r in load(run/'ablations'/str(seed)/(split+'.json'))}
            alternate={v['id']:v for v in load(run/'local_point_format'/str(seed)/'dev.json')} if split=='dev' else {}
            for j,k in enumerate(keys):
                y=ord(gold[k]['answer'])-65
                for a in arms:
                    if (k,a) in common: answers=common[k,a]
                    elif a=='Pure-Local (point format)': answers=alternate[k]['predictions']
                    elif a=='Pure-Local': answers=load(run/'pure_local'/str(seed)/'rows'/(k+'.json'))['predictions']
                    else: answers=sealed[k]['predictions'][a]
                    row=lookup[a,seed,k]
                    assert row['source_group']==groups[k] and row['family']==gold[k]['family']
                    assert answers==list(map(int,row['rotation_predictions'].split(',')))
                    assert len(answers)==len(byid[k]['options']) and int(row['correct_option'])==y
                    values=[int(answers[0]==y),int(all(v==y for v in answers))]
                    assert values==[int(row['vanilla']),int(row['circular'])]
                    scores[a][:,seed_index,j]=values
        for i,metric in enumerate(('vanilla','circular')):
            for a,z in scores.items():
                expected=s['arms'][a][metric]
                assert z[i].sum(axis=1).tolist()==expected['per_seed_counts']
                np.testing.assert_allclose(interval(z[i]),expected['ci95'],rtol=0,atol=1e-12)
            for a,b in itertools.combinations(arms,2):
                v=s['paired'][b+' minus '+a][metric]
                delta=scores[b][i]-scores[a][i]
                assert (delta>0).sum(axis=1).tolist()==v['wrong_to_right'] and (delta<0).sum(axis=1).tolist()==v['right_to_wrong']
                np.testing.assert_allclose(interval(delta),v['delta']['ci95'],rtol=0,atol=1e-12)
        details[split]=dict(questions=den,source_groups=len(unique),rows=len(entries),arms=len(arms))
    result=dict(status='passed',script_sha256=hash_file(Path(__file__)),metrics_sha256=hash_file(report/'metrics.json'),
                questions_sha256=hash_file(report/'questions.tsv'),splits=details)
    (report/'independent_recount.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__': audit(Path(sys.argv[1]),Path(sys.argv[2]))
