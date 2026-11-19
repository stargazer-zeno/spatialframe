"""Prepare official-only SFT additions and run blind visual relabeling; see --help."""
import argparse
import csv
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import native_official as n
from mirrorframe import pipeline_full as api


def prepare(dest):
    prior=n.A/'native_official_v2'
    if dest.exists(): raise FileExistsError(dest)
    inv=n.rows(n.A/'pipeline_full_v1/inventory.jsonl')
    audit=json.loads((n.ROOT/'artifacts/pipeline_full_v1/inventory_audit/audit.json').read_text())
    assert audit['inventory_sha256']==api.sha256(n.A/'pipeline_full_v1/inventory.jsonl')
    blocked=set(audit['training_exclusion_ids'])
    dec={r['image']:r for r in csv.DictReader((n.ROOT/'data/mirrorqa_dedup_v1/dedup_decisions.csv').read_text().splitlines())}
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while x!=parent[x]:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(a,b):parent[find(a)]=find(b)
    for d in dec.values():join(d['sha256'],'official:'+d['source_group'])
    for r in inv:
        join(r['image_sha256'],'inventory:'+r['component'])
        join(r['image_sha256'],'pixel:'+r['pixel_sha256'])
    protected={find(r['image_sha256']) for r in inv if r['split']!='train' or not r['training_eligible'] or r['id'] in blocked}
    snapshot=json.loads((n.ROOT/'data/mirrorqa_dedup_v1/build_summary.json').read_text())
    official={}
    for s in ('train','val','test'):
        f=n.OFF/'vqa_files'/f'{s}.jsonl'
        assert api.sha256(f)==snapshot['source_jsonl_sha256'][s]
        official[s]=n.rows(f)
    hold={find(dec[r['image']]['sha256']) for s in ('val','test') for r in official[s]}
    pmanifest=json.loads((prior/'manifest.json').read_text())
    for f,h in pmanifest['outputs'].items():assert api.sha256(prior/f)==h
    data={f.stem:n.rows(f) for f in prior.glob('*.jsonl') if f.stem!='excluded'}
    old={r['id'] for r in data['train_inputs']}
    seen={find(r['image_sha256']) for r in data['sources'] if r['split']=='train'}
    assert seen.isdisjoint(hold|protected)
    queue=[];ledger=[]
    for r in official['train']:
        name=r['image'];qid=n.digest(name.encode())[:20];d=dec[name];sha=d['sha256'];g=find(sha)
        reason=('v2' if qid in old else 'official_holdout' if g in hold else 'historical_protection' if g in protected else 'duplicate_group' if g in seen else 'additional')
        ledger.append(dict(image=name,id=qid,reason=reason))
        if reason!='additional':continue
        seen.add(g);image=n.OFF/'images'/name
        assert api.sha256(image)==sha
        with n.Image.open(image) as im:im.load()
        inputs=dict(id=qid,image=str(image),question=r['question'],options=r['options'])
        data['train_inputs'].append(inputs)
        data['train_gold'].append(dict(id=qid,n=len(r['options']),answer=r['answer'],family=d['family']))
        data['sources'].append(dict(id=qid,split='train',source_group=g,image_sha256=sha,annotation_scope='official_gold_only',reviewed_answer=None,evidence_verified=False))
        queue.append(dict(**inputs,image_sha256=sha,category='human' if d['family']=='human2' else 'animal'))
    data.update(relabel_queue=queue,official_train_ledger=ledger)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)/'dataset';out.mkdir()
        for k,v in data.items():n.write(out/(k+'.jsonl'),v)
        for s in ('val','test'):
            for t in ('inputs','gold'):
                f=f'{s}_{t}.jsonl';assert api.sha256(out/f)==api.sha256(prior/f)
        api.atom(out/'manifest.json',dict(counts=Counter(r['family'] for r in data['train_gold']),dispositions=Counter(r['reason'] for r in ledger),parent_manifest=api.sha256(prior/'manifest.json'),outputs={f.name:api.sha256(f) for f in out.iterdir()}))
        out.rename(dest)


def relabel(dest,run):
    cfg=api.load_config(api.ENV);run.mkdir(parents=True,exist_ok=True)
    with api.exclusive(run):
        q=dest/'relabel_queue.jsonl'; manifest=json.loads((dest/'manifest.json').read_text());assert api.sha256(q)==manifest['outputs'][q.name]
        bind=dict(queue=api.sha256(q),model=cfg['VLM_MODEL'],base=cfg['VLM_BASE_URL'],processor=api.sha256(Path(api.__file__)),runner=api.sha256(Path(__file__)))
        conf=run/'protocol.json'
        if conf.exists():assert json.loads(conf.read_text())==bind
        else:api.atom(conf,bind)
        client=api.Api(cfg,run);rows=n.rows(q);counts=Counter()
        def process(r):
            if client.stop.is_set():raise RuntimeError('circuit open')
            return api.annotate(client,r)
        # Complete a real smoke before allowing the four concurrent workers.
        try:
            for batch in (rows[:1],rows[1:]):
                with ThreadPoolExecutor(4) as pool:
                    for res in pool.map(process,batch):
                        counts[res['status']]+=1
                        api.atom(run/'status.json',dict(state='running',counts=counts,total=len(rows)))
        except Exception as e:
            api.atom(run/'status.json',dict(state='interrupted',error=type(e).__name__,counts=counts,total=len(rows)));raise
        api.atom(run/'status.json',dict(state='complete',counts=counts,total=len(rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','relabel']);p.add_argument('dest',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.stage=='prepare':prepare(a.dest)
    else:relabel(a.dest,a.run)
