"""Independently verify S0 manifests, decode all views, recount original denominators and emit audit receipts.

Usage: python scripts/v3_s0_recount.py. Input is the v1 NAS release and its raw
snapshots. Exclusion IDs identify train-overlapping evaluation items for later use.
"""
import argparse
import hashlib
import io
import itertools
import json
import struct
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
from PIL import Image

ASSETS = Path('/root/nas/datasets/spatial_benchmarks_v3/v1')
REPORT = Path(__file__).resolve().parents[1]/'reports/v3_s0_readiness'
PUBLIC = set('id benchmark subset image image_sha256 extra_images question options source_group'.split())
FILES = ('legacy','BLINK','CV-Bench','3DSRBench','COMFORT')


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(data):
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert('RGB')
        return hashlib.sha256(struct.pack('>II',*rgb.size)+rgb.tobytes()).hexdigest()


@lru_cache(maxsize=None)
def image_hash(root, rel, expected):
    path = (root/rel).resolve()
    verify(path.is_relative_to((root/'images').resolve()) and path.stem==expected,rel)
    data = path.read_bytes()
    verify(hashlib.sha256(data).hexdigest()==expected,rel)
    return pixel_hash(data)


def validate(row,gold):
    verify(set(row)==PUBLIC,'public schema')
    verify(row['id']==gold['id'],'public/private join')
    for key in ('id','benchmark','subset','question','source_group'):
        verify(isinstance(row[key],str) and row[key].strip(),key)
    opts = row['options']
    verify(isinstance(opts,list) and len(opts)>=2 and all(isinstance(s,str) and s.strip() for s in opts),'options')
    verify(len(set(opts))==len(opts),'duplicate options')
    answer = gold['answer_index']
    if row['benchmark']=='COMFORT' and row['subset']=='unspecified':
        verify(answer is None and gold['ambiguous_reference'],'ambiguous reference')
    else:
        verify(type(answer) is int and 0<=answer<len(opts),'invalid answer')
    verify(isinstance(row['extra_images'],list),'extra images')
    for image in row['extra_images']:
        verify(set(image)=={'image','image_sha256'},'extra image schema')


def upstream_counts(names):
    raw = ASSETS/'raw'
    expected = Counter({'MirrorQA/train':2247,'MirrorQA/dev':556,'MirrorQA/test':1107,
                        'P5-CrossConsensus/body':174,'P5-CrossConsensus/screen':283,
                        'P5-312/body':312,'P5-312/screen':312})
    if 'legacy' not in names:
        expected.clear()
    for path in ((raw/'BLINK').glob('*/*.parquet') if 'BLINK' in names else []):
        expected['BLINK/'+path.parent.name] = pq.ParquetFile(path).metadata.num_rows
    for path in ((raw/'CV-Bench').glob('*.parquet') if 'CV-Bench' in names else []):
        for r in pq.read_table(path,columns=['task']).to_pylist():
            if r['task']!='Count':
                expected['CV-Bench/'+r['task']]+=1
    for sub in (('3DSRBench','HSSD') if '3DSRBench' in names else []):
        path, = (raw/sub).rglob('*.parquet')
        columns = ['category','qid'] if sub=='HSSD' else ['category']
        for r in pq.read_table(path,columns=columns).to_pylist():
            if r.get('qid','').rsplit('-',1)[-1] in {'1','2','3'}:
                continue
            expected['3DSRBench/'+r['category']]+=1
    for stem in (('comfort_ball','comfort_car_ref_facing_left','comfort_car_ref_facing_right') if 'COMFORT' in names else []):
        with ZipFile(raw/'COMFORT'/(stem+'.zip')) as z:
            n = sum(len(json.loads(z.read(name))['mapping']) for name in z.namelist()
                    if name.endswith('/config.json') and '__MACOSX' not in name)
            for frame in (('camera',) if stem=='comfort_ball' else ('camera','intrinsic','addressee','unspecified')):
                expected['COMFORT/'+frame]+=n
    return expected


def save(name, data):
    path = REPORT/name
    path.write_text(json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def recount(names=FILES):
    counts = Counter()
    folds = {}
    fold_counts = Counter()
    pairs = defaultdict(lambda:defaultdict(set))
    groups = defaultdict(set)
    eval_images = defaultdict(lambda:defaultdict(set))
    train = set()
    ids = set()
    files = {}
    flip = defaultdict(set)
    sympl = Counter()
    provenance = Counter()
    for name in names:
        pub,gold = [ASSETS/d/(name+'.jsonl') for d in ('public_inputs','sealed_gold')]
        for path in (pub,gold):
            files[str(path.relative_to(ASSETS))] = file_hash(path)
        with pub.open() as ps, gold.open() as gs:
            for p,g in zip(ps,gs,strict=True):
                r, ref = json.loads(p),json.loads(g)
                validate(r,ref)
                bench,subset,uid = r['benchmark'],r['subset'],r['id']
                verify(uid not in ids,'duplicate id')
                ids.add(uid)
                counts[bench+'/'+subset]+=1
                views = [r,*r['extra_images']]
                if bench=='BLINK' and subset=='Multi-view_Reasoning':
                    verify(len(views)==2,'multiview pair')
                pixels = {image_hash(ASSETS,v['image'],v['image_sha256']) for v in views}
                groups[bench].update(pixels)
                if bench=='MirrorQA' and subset=='train':
                    train.update(pixels)
                    f = ref['fold']
                    verify(0<=f<=4 and folds.setdefault(r['source_group'],f)==f,'split family across folds')
                    fold_counts[f]+=1
                else:
                    for h in pixels:
                        eval_images[bench][h].add(uid)
                if ref.get('pair_id'):
                    pairs[bench][ref['pair_id']].add((subset,r['image_sha256']))
                if bench=='3DSRBench':
                    flip[ref['source']+'/'+ref['flip_pair_id']].add(ref['flipped'])
                    provenance[ref['source']]+=1
                    if ref['sympl_allocentric_subset']:
                        sympl[ref['sympl_category']]+=1
    verify(counts==upstream_counts(names),'source denominator mismatch: '+str(counts))
    for bench,n in ([('P5-CrossConsensus',121),('P5-312',312)] if 'legacy' in names else []):
        verify(len(pairs[bench])==n and all({x[0] for x in v}=={'body','screen'} and
               len({x[1] for x in v})==1 for v in pairs[bench].values()),'P5 pair mismatch')
    overlap = {}
    for b,pix in eval_images.items():
        hits = sorted(train & pix.keys())
        overlap[b] = dict(pixel_count=len(hits),pixel_sha256=hits,
                          exclude_ids=sorted({uid for h in hits for uid in pix[h]}))
    return dict(counts=counts, train_unique_pixels=len(train), folds=fold_counts,
                complete_flip_pairs=sum(v=={True,False} for v in flip.values()),
                unpaired_flip_groups=sum(len(v)==1 for v in flip.values()),sympl=sympl,
                source_counts_3dsr=provenance,p5_pairs={k:len(v) for k,v in pairs.items()},
                unique_pixels={k:len(v) for k,v in groups.items()},
                pairwise_pixels={a+' / '+b:len(groups[a]&groups[b]) for a,b in itertools.combinations(sorted(groups),2)},
                mirrorqa_train_overlap=overlap,files=files)


def publish(available=False):
    from v3_s0_fetch import SOURCES
    names = [name for name in FILES if (ASSETS/'public_inputs'/(name+'.jsonl')).exists()] if available else FILES
    result = recount(names)
    result['verified_manifests'] = list(names)
    result['pending_manifests'] = sorted(set(FILES)-set(names))
    save('independent_recount.json',result)
    snapshots = {}
    pending = []
    for _,repo,rev,dest,keep in SOURCES:
        path = dest/'symguard_snapshot.json'
        if not path.exists():
            pending.append(repo)
            continue
        receipt = json.loads(path.read_bytes())
        verify(receipt['revision']==rev and receipt['repo']==repo and receipt['files'],repo)
        if keep:
            verify(set(keep)==set(receipt['files']),repo)
        verify(all((dest/n).is_file() for n in receipt['files']),repo)
        snapshots[repo] = dict(path=str(path),sha256=file_hash(path),**receipt)
    smoke = REPORT/'tool_3d_smoke.json'
    smoke_ok = False
    if smoke.exists():
        tool = json.loads(smoke.read_bytes())
        smoke_ok = (tool.get('f_px',0)>0 and bool(tool.get('objects',[None])[0])
                    and len(tool.get('oa',{}).get('p_oa',[]))==360 and tool.get('fusion',{}).get('pose_joints',0)>0)
    tests = REPORT/'unittest.log'
    log = tests.read_text() if tests.exists() else ''
    match = re.search(r'Ran (\d+) tests .*?\n\s*OK(?:\n|$)',log,re.S)
    tested = int(match[1]) if match else 0
    complete = not pending and not result['pending_manifests'] and smoke_ok and tested>=610
    status = dict(status='complete' if complete else 'in_progress',snapshots=snapshots,pending_snapshots=pending,
                  verified_manifests=list(names),pending_manifests=result['pending_manifests'],
                  global_pixel_audit_complete=not result['pending_manifests'],
                  mirrorqa_train_overlap=result['mirrorqa_train_overlap'],smoke_verified=smoke_ok,tests_passed=tested)
    save('readiness.json',status)
    if complete:
        seal = {p.name:file_hash(p) for p in [REPORT/'protocol.json',REPORT/'readiness.json',
                REPORT/'independent_recount.json',smoke,tests]}
        save('seal.json',dict(status='complete',reports=seal,manifests=result['files']))
    elif not available:
        raise ValueError('readiness incomplete; consult readiness.json')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--available',action='store_true',help='publish explicitly partial counts while downloads run')
    publish(parser.parse_args().available)
