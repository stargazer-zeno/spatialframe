"""Publish the accepted native training set after retiring split-only internal holdouts. Pass a new destination."""
import argparse
import csv
import hashlib
import io
import json
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from native_official import A, ROOT, OFF, digest, rows, write
from mirrorframe.io import sha256

ROLES = {'dev', 'final', 'calibration', 'new_eval', 'protected_evaluation'}


def publish(dest):
    if dest.exists():
        raise FileExistsError(dest)
    previous, v3 = A/'native_final_review_v1', A/'native_official_v3'
    dependencies = {}

    def bind(p):
        dependencies[str(p)] = sha256(p)
        return p

    def read(p):
        return json.loads(bind(p).read_text())

    for release in (previous, v3):
        for name, expected in read(release/'manifest.json')['outputs'].items():
            assert sha256(release/name) == expected, name
    official = {}
    snapshot = read(ROOT/'data/mirrorqa_dedup_v1/build_summary.json')
    for split in ('train','val','test'):
        p = bind(OFF/'vqa_files'/f'{split}.jsonl')
        assert dependencies[str(p)] == snapshot['source_jsonl_sha256'][split]
        official[split] = rows(p)
    dec = {r['image']:r for r in csv.DictReader(bind(ROOT/'data/mirrorqa_dedup_v1/dedup_decisions.csv').read_text().splitlines())}
    inventory = bind(A/'pipeline_full_v1/inventory.jsonl')
    inv = rows(inventory)
    protected = {r['pair_id'] for r in rows(bind(A/'pipeline_1k_v1/exposure.jsonl')) if r['protected_evaluation']}
    audit = read(ROOT/'artifacts/pipeline_full_v1/inventory_audit/audit.json')
    assert audit['inventory_sha256']==dependencies[str(inventory)]
    audit_block = set(audit['training_exclusion_ids'])
    old_near = {e[k] for e in rows(bind(A/'expansion_v1/near_candidates.jsonl')) for k in ('a','b')}
    isolation = read(A/'pipeline_1k_v1/source_isolation.json')
    unretained = {sid for group in isolation['groups'] for sid in group['members'] if sid!=group['retained']}
    parent = {}

    def group(x):
        parent.setdefault(x,x)
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x

    def join(x,y):
        parent[group(x)]=group(y)

    for d in dec.values():
        join(d['sha256'],'official:'+d['source_group'])
    by_hash=defaultdict(list)
    for r in inv:
        h=r['image_sha256']
        by_hash[h].append(r)
        join(h,'inventory:'+r['component'])
        join(h,'pixel:'+r['pixel_sha256'])
    others=defaultdict(list)
    for r in inv:
        others[group(r['image_sha256'])].append(r)
    holdout={group(dec[r['image']]['sha256']) for split in ('val','test') for r in official[split]}
    orig={digest(r['image'].encode())[:20]:r for r in official['train']}
    gold={r['id']:r for r in rows(previous/'train_gold.jsonl')}
    inputs={r['id']:r for r in rows(previous/'train_inputs.jsonl')}
    old=set(gold)
    assert old==set(inputs) and len(old)==1627 and len(orig)==3880
    # Keep existing accepted representatives first. Non-accepted v3 rows are not training rows here.
    used={group(dec[orig[k]['image']]['sha256']) for k in old}
    inherited_groups=len(used)
    assert not used&holdout
    index={r['id']:r for r in rows(previous/'accepted_annotation_index.jsonl')}
    ledger={r['id']:r for r in rows(v3/'official_train_ledger.jsonl')}
    decisions=[]; additions=set(); sources={}
    for k,o in orig.items():
        if k not in index or ledger[k]['reason']!='historical_protection': continue
        name=o['image']; d=dec[name]; h=d['sha256']; exact=by_hash[h]
        roles=sorted({r['split'] for r in exact})
        if len(roles)!=1 or roles[0] not in ROLES: continue
        g=group(h); members=others[g]; flags=set()
        if g in holdout:flags.add('official_holdout')
        if g in used:flags.add('already_represented')
        for m in members:
            sid=m['id']
            if sid in protected:flags.add('explicit_evaluation_protection')
            if sid in audit_block or sid in old_near:flags.add('unresolved_similarity')
            if sid in unretained:flags.add('duplicate_adjudication')
            if not m['training_eligible'] and sid not in protected|old_near:
                flags.add('other_inventory_training_veto')
            if m['split'] not in ROLES|{'train'}:flags.add('unresolved_role')
        accepted=not flags
        decisions.append(dict(id=k,image=name,image_sha256=h,source_group=g,old_split=roles[0],
                              group_inventory_ids=[m['id'] for m in members],
                              inventory_ids=[m['id'] for m in exact],
                              exposure_records={m['id']:m['historical_exposure'] for m in members if m['historical_exposure']},
                              decision='restore' if accepted else 'retain_exclusion',reasons=sorted(flags)))
        if not accepted:continue
        used.add(g);additions.add(k)
        inputs[k]=dict(id=k,image=str(OFF/'images'/name),question=o['question'],options=o['options'])
        gold[k]=dict(id=k,n=len(o['options']),answer=o['answer'],family=d['family'])
    assert len(decisions)==858
    selected=[k for k in orig if k in inputs]
    assert set(selected)==old|additions and set(selected)<=index.keys()
    for k in selected:
        h=dec[orig[k]['image']]['sha256']
        sources[k]=dict(id=k,image_sha256=h,source_group=group(h),origin='restored' if k in additions else 'inherited')
    assert len({s['source_group'] for s in sources.values()})==inherited_groups+len(additions) and used.isdisjoint(holdout)

    def verify(k):
        o=orig[k]; x=inputs[k]; label=index[k]
        assert sha256(label['annotation_path'])==label['annotation_sha256']
        assert (Path(x['image']).name,x['question'],x['options'],gold[k]['answer'])==(o['image'],o['question'],o['options'],o['answer'])
        b=Path(x['image']).read_bytes()
        assert hashlib.sha256(b).hexdigest()==sources[k]['image_sha256']
        with Image.open(io.BytesIO(b)) as im:im.load()
    with ThreadPoolExecutor(12) as pool:list(pool.map(verify,selected))

    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out=Path(temp)/'release';out.mkdir()
        for name,records in dict(train_inputs=[inputs[k] for k in selected],train_gold=[gold[k] for k in selected],
                                 sources=[sources[k] for k in selected],annotations=[dict(index[k],training_eligible=True,
                                 previous_training_eligible=index[k]['training_eligible']) for k in selected],review_858=decisions).items():
            write(out/(name+'.jsonl'),records)
        summary=dict(previous=len(old),previous_groups=inherited_groups,final_groups=len(used),reviewed=len(decisions),restored=len(additions),total=len(selected),
                     family=Counter(gold[k]['family'] for k in selected),added_family=Counter(gold[k]['family'] for k in additions),
                     breakdown=Counter('+'.join(r['reasons']) or 'restore' for r in decisions),
                     old_split={s:dict(Counter(r['decision'] for r in decisions if r['old_split']==s)) for s in sorted(ROLES)})
        (out/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
        manifest=dict(inputs=dependencies,outputs={p.name:sha256(p) for p in out.iterdir()},
                      evaluation={f:sha256(v3/f) for f in ('val_inputs.jsonl','val_gold.jsonl','test_inputs.jsonl','test_gold.jsonl')})
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        out.rename(dest)
    print(json.dumps(summary))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('dest',type=Path);publish(cli.parse_args().dest)
