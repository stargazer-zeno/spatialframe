"""Freeze original MirrorQA inputs and score submitted option letters; run with --help."""
import argparse
import csv
import hashlib
import io
import json
import string
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / 'data/annotations'
OFF = Path('/root/nas/MirrorReasoning/Dataset')
LETTERS = string.ascii_uppercase


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, records):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))


def rotated(options, shift):
    return [LETTERS[i] + options[(i + shift) % len(options)][1:] for i in range(len(options))]


def score(gold, predictions, circular=False):
    """Prediction contract: one actual option-letter response per (id, shift)."""
    submitted = {}
    for r in predictions:
        key = r['id'], r['shift']
        if type(key[1]) is not int or key in submitted:
            raise ValueError('invalid shift or duplicate prediction')
        submitted[key] = r['prediction']
    expected = set()
    counts = Counter()
    for r in gold:
        n = r['n']
        ok = True
        for k in range(n if circular else 1):
            key = r['id'], k
            if key in expected or key not in submitted:
                raise ValueError('duplicate gold or incomplete predictions')
            expected.add(key)
            answer = LETTERS[(LETTERS.index(r['answer']) - k) % n]
            ok &= str(submitted[key]).strip().upper() == answer
        counts[r['family']] += int(ok)
    if submitted.keys() != expected:
        raise ValueError('unexpected prediction')
    return {'correct': sum(counts.values()), 'total': len(gold), 'by_family_correct': dict(counts),
            'by_family_total': dict(Counter(r['family'] for r in gold))}


def freeze(dest, expand=False):
    if dest.exists():
        raise FileExistsError(dest)
    files = {}
    def bind(p):
        files[str(p)] = digest(p.read_bytes())
        return p
    invpath = bind(A/'pipeline_full_v1/inventory.jsonl')
    inv = rows(invpath)
    audit = json.loads(bind(ROOT/'artifacts/pipeline_full_v1/inventory_audit/audit.json').read_text())
    assert audit['inventory_sha256'] == files[str(invpath)]
    blocked = set(audit['training_exclusion_ids'])
    rel = A/'pipeline_full_release_v1'
    native = A/'experiment_inventory_v1'
    src = rows(bind(rel/'sources.jsonl'))
    q = {r['question_id']:r for p in [rel/'animal_inputs.jsonl',native/'human_native_inputs.jsonl'] for r in rows(bind(p))}
    sup = {r['question_id']:r for p in [rel/'supervision.jsonl',native/'human_native_supervision.jsonl'] for r in rows(bind(p))}
    human = {r['source_id']:r['native_question_id'] for r in rows(bind(native/'human_native_dispositions.jsonl')) if r['status']=='scorable'}
    paired = {r['source_id'] for r in rows(native/'human_native_dispositions.jsonl') if r['status']=='paired_label_only'}
    inventory = {r['id']:r for r in inv}
    dec = {r['image']:r for r in csv.DictReader(bind(ROOT/'data/mirrorqa_dedup_v1/dedup_decisions.csv').read_text().splitlines())}
    snapshot = json.loads(bind(ROOT/'data/mirrorqa_dedup_v1/build_summary.json').read_text())
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def join(a,b):
        parent[find(a)] = find(b)
    for d in dec.values():
        join(d['sha256'], 'official:'+d['source_group'])
    for r in inv:
        join(r['image_sha256'], 'inventory:'+r['component'])
        join(r['image_sha256'], 'pixel:'+r['pixel_sha256'])
    protected = {find(r['image_sha256']) for r in inv if r['split']!='train' or not r['training_eligible'] or r['id'] in blocked}
    official = {}
    roles = defaultdict(set)
    oldroles = defaultdict(set)
    for s in ('train','val','test'):
        p = bind(OFF/'vqa_files'/f'{s}.jsonl')
        assert files[str(p)] == snapshot['source_jsonl_sha256'][s]
        for r in rows(p):
            n = r['image']
            assert n not in official
            official[n] = s,r
            roles[find(dec[n]['sha256'])].add(s)
            oldroles[dec[n]['source_group']].add(s)
    allowed = {}
    excluded = []
    candidates = Counter()
    for r in src:
        if r['split']!='train':
            continue
        sid = r['source_id']
        n = Path(r['image']).name
        qid = human.get(sid) if r['category']=='human' else r['question_ids'][0]
        reason = None
        if n not in official or official[n][0]!='train':
            reason = 'outside_official_train'
        elif oldroles[dec[n]['source_group']]!={'train'}:
            reason = 'official_group_overlap'
        elif not qid and not (expand and sid in paired):
            reason = 'no_reviewed_native_question'
        else:
            _, orig = official[n]
            assert dec[n]['sha256']==r['image_sha256']
            binding = q[qid] if qid else inventory[sid]
            assert (binding['question'],binding['options'])==(orig['question'],orig['options'])
            candidates[r['category']]+=1
            g = find(r['image_sha256'])
            if roles[g]!={'train'} or g in protected:
                reason = 'linked_holdout_or_historical_exclusion'
            elif not qid:
                assert inventory[sid]['image_sha256']==dec[n]['sha256']
                allowed[n] = dict(source_id=sid, annotation_question=None, reviewed_answer=None,
                                  annotation_scope='paired_only', evidence_verified=False)
            else:
                ans = sup[qid]
                idx = ans['option_index'] if 'option_index' in ans else next(int(i) for i,v in q[qid]['option_mapping'].items() if v==ans['semantic_answer'])
                allowed[n] = dict(source_id=sid, annotation_question=qid, reviewed_answer=LETTERS[idx], evidence_verified=False)
        if reason:
            excluded.append(dict(source_id=sid,image=n,reason=reason))
    assert candidates=={'human':918 if expand else 365,'animal':788}
    buckets=defaultdict(list)
    images={}
    for n,(s,r) in official.items():
        if s=='train' and n not in allowed: continue
        d=dec[n]; g=find(d['sha256'])
        if s=='val' and 'test' in roles[g]:
            excluded.append(dict(image=n,reason='validation_overlaps_test'))
            continue
        id_=digest(n.encode())[:20]; options=r['options']
        assert len(options) in (2,4) and r['answer'] in LETTERS[:len(options)] and all(o.startswith(LETTERS[i]+'.') for i,o in enumerate(options))
        images[n]=d['sha256']
        buckets[s+'_inputs'].append(dict(id=id_,image=str(OFF/'images'/n),question=r['question'],options=options))
        buckets[s+'_gold'].append(dict(id=id_,n=len(options),answer=r['answer'],family=d['family']))
        buckets['sources'].append(dict(id=id_,split=s,source_group=g,image_sha256=d['sha256'],**allowed.get(n,{})))
    assert len(buckets['test_inputs'])==1107
    def verify(n):
        b=(OFF/'images'/n).read_bytes()
        if digest(b)!=images[n]: raise ValueError(n)
        with Image.open(io.BytesIO(b)) as im: im.load()
    with ThreadPoolExecutor(12) as pool: list(pool.map(verify,images))
    buckets['excluded']=excluded
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)/'release';out.mkdir()
        for k,v in buckets.items(): write(out/(k+'.jsonl'),v)
        manifest=dict(candidates=candidates,counts={s:dict(Counter(r['family'] for r in buckets[s+'_gold'])) for s in ('train','val','test')}, inputs=files, outputs={p.name:digest(p.read_bytes()) for p in sorted(out.iterdir())})
        if expand:
            prior = A/'native_official_v1'
            for split in ('val','test'):
                for kind in ('inputs','gold'):
                    name=f'{split}_{kind}.jsonl'
                    assert (out/name).read_bytes()==(prior/name).read_bytes()
            manifest['training_policy']='released_train_images_with_official_original'
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        out.rename(dest)
    print(json.dumps(manifest['counts']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__); subs=cli.add_subparsers(dest='cmd',required=True)
    subs.add_parser('freeze').add_argument('dest',type=Path)
    subs.add_parser('expand').add_argument('dest',type=Path)
    sc=subs.add_parser('score');sc.add_argument('gold',type=Path);sc.add_argument('predictions',type=Path);sc.add_argument('--circular',action='store_true')
    args=cli.parse_args()
    if args.cmd in ('freeze','expand'): freeze(args.dest, args.cmd=='expand')
    else: print(json.dumps(score(rows(args.gold),rows(args.predictions),args.circular)))
