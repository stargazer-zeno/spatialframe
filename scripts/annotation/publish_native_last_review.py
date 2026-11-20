"""Publish verified original-question review tables; pass finished RUN and a new directory."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile

from check_native_last_review import check, ACCEPT
from native_official import A, OFF, digest, rows, write
from mirrorframe.io import sha256


def publish(run, dest):
    if dest.exists():
        raise FileExistsError(dest)
    result = check(run)
    summary = result['verified_final']
    v3 = A/'native_official_v3'
    source = {r['id']: r for r in rows(v3/'sources.jsonl')}
    legacy = {r['source_id']: r for r in rows(A/'pipeline_full_release_v1/sources.jsonl')}
    records = rows(run/'dispositions.jsonl')
    audit = {r['id']:r for r in records}
    official = {digest(r['image'].encode())[:20]:r for r in rows(OFF/'vqa_files/train.jsonl')}
    assert set(audit) == set(official)
    def bind(r):
        old = r['final_status']=='existing_review'
        if old:
            src = source[r['id']]
            l = legacy[src['source_id']]
            p = Path(l['annotation'])
            assert sha256(p)==l['annotation_sha256']
        else:
            p = Path(r['label_file'])
        label = json.loads(p.read_text())
        return dict(id=r['id'], annotation_path=str(p), annotation_sha256=sha256(p),
                    review=r['final_status'], training_eligible=r['training_eligible'],
                    evidence_verified=False, human_review=None)
    keep = [r for r in records if r['final_status'] in ACCEPT]
    with ThreadPoolExecutor(12) as pool:
        labels = list(pool.map(bind,keep))
    gold = rows(run/'train_gold.jsonl')
    train = rows(run/'train_inputs.jsonl')
    ids = {x['id'] for x in gold}
    assert ids=={r['id'] for r in labels if r['training_eligible']}
    assert len(ids)==len(gold)==len(train)==summary['review_accepted_train']
    assert [x['id'] for x in gold]==[x['id'] for x in train]
    for x,g in zip(train,gold):
        ref=official[g['id']]
        assert (x['question'],x['options'],Path(x['image']).name,g['answer'])==(ref['question'],ref['options'],ref['image'],ref['answer'])
    for key in ('source_group','image_sha256'):
        train_keys={source[k][key] for k in ids}
        assert train_keys.isdisjoint({r[key] for r in source.values() if r['split'] in ('val','test')})
    extra=dict(recovered_accepted=sum(r['annotation_outcome'] in ('unresolved_after_review','technical_error_pending') for r in keep),
               recovered_accepted_train=sum(r['id'] in ids and r['annotation_outcome'] in ('unresolved_after_review','technical_error_pending') for r in keep),
               training_family=dict(Counter(x['family'] for x in gold)))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)/'release';out.mkdir()
        for name in ('train_inputs.jsonl','train_gold.jsonl','dispositions.jsonl','groups.json','protocol.json','summary.json'):
            shutil.copyfile(run/name,out/name)
        write(out/'accepted_annotation_index.jsonl',labels)
        (out/'verification.json').write_text(json.dumps(dict(**result,**extra),indent=2)+'\n')
        manifest=dict(run=str(run.resolve()),parent=str(v3),official_split_sha256=sha256(OFF/'vqa_files/train.jsonl'),
                      outputs={p.name:sha256(p) for p in sorted(out.iterdir())})
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        out.rename(dest)
    print(json.dumps(extra))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('run',type=Path);cli.add_argument('dest',type=Path)
    args=cli.parse_args();publish(args.run,args.dest)
