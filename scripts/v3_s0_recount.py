"""Independently verify S0 manifests, decode all views, recount original denominators and emit audit receipts.

Usage: python scripts/v3_s0_recount.py. Input is the v1 NAS release and its raw
snapshots. Exclusion IDs identify train-overlapping evaluation items for later use.
"""
import argparse
import hashlib
import io
import itertools
import math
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
    encoded = (json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if (REPORT/'seal.json').exists():
        verify(path.is_file() and path.read_bytes()==encoded,'sealed report changed: '+name)
        return
    pending = path.with_suffix('.tmp')
    pending.write_bytes(encoded)
    pending.replace(path)


def original_3dsr_images(references, train):
    """Decode the original released COCO/HSSD images once, including sources of FlipEval variants."""
    receipts = []
    source_pixels = set()
    unreferenced = 0
    overlaps = defaultdict(set)
    for source, filename in [('3DSRBench','coco_images.zip'),('HSSD','images.zip')]:
        path = ASSETS/'raw'/source/filename
        with ZipFile(path) as archive:
            by_name = defaultdict(list)
            for member in archive.namelist():
                if '__MACOSX' not in member:
                    by_name[Path(member).name].append(member)
            referenced_members = set()
            for source_url, ids in sorted(references[source].items()):
                key = Path(source_url).name
                matches = by_name[key]
                verify(len(matches)==1,f'original image lookup {source}/{key}: {matches}')
                referenced_members.add(matches[0])
                data = archive.read(matches[0])
                pixels = pixel_hash(data)
                source_pixels.add(pixels)
                receipts.append(dict(archive=filename,member=matches[0],bytes=len(data),
                                     sha256=hashlib.sha256(data).hexdigest(),pixel_sha256=pixels))
                if pixels in train:
                    overlaps[pixels].update(ids)
            for member in sorted(set(archive.namelist())-referenced_members):
                if '__MACOSX' in member or Path(member).suffix.lower() not in {'.jpg','.jpeg','.png'}:
                    continue
                data = archive.read(member)
                receipts.append(dict(archive=filename, member=member, bytes=len(data), referenced=False,
                                     sha256=hashlib.sha256(data).hexdigest(), pixel_sha256=pixel_hash(data)))
                unreferenced += 1
    index = ASSETS/'original_3dsr_images.jsonl'
    content = ''.join(json.dumps(r,sort_keys=True)+'\n' for r in receipts).encode()
    if index.exists():
        verify(index.read_bytes()==content,'original source index changed')
    else:
        index.write_bytes(content)
    return dict(images=len(receipts),referenced_images=len(receipts)-unreferenced,unreferenced_images=unreferenced,
                unique_pixels=len(source_pixels),index=str(index),sha256=hashlib.sha256(content).hexdigest(),
                pixel_sha256=sorted(overlaps),exclude_ids=sorted({i for ids in overlaps.values() for i in ids})), source_pixels


def recount(names=FILES, allow_pending_originals=False):
    counts = Counter()
    folds = {}
    fold_counts = Counter()
    pairs = defaultdict(lambda:defaultdict(set))
    groups = defaultdict(set)
    eval_images = defaultdict(lambda:defaultdict(set))
    train = set()
    training_ids = defaultdict(list)
    evaluation_groups = defaultdict(lambda:defaultdict(set))
    source_group_by_id = {}
    mirror_splits = defaultdict(set)
    ids = set()
    files = {}
    flip = defaultdict(set)
    flip_groups = {}
    sympl = Counter()
    provenance = Counter()
    references = defaultdict(lambda:defaultdict(set))
    comfort_angles = defaultdict(list)
    comfort_scored = Counter()
    comfort_endpoints = Counter()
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
                if bench=='MirrorQA':
                    mirror_splits[subset].update(pixels)
                if bench=='MirrorQA' and subset=='train':
                    train.update(pixels)
                    for h in pixels:
                        training_ids[h].append(ref['source_id'])
                    f = ref['fold']
                    verify(0<=f<=4 and folds.setdefault(r['source_group'],f)==f,'split family across folds')
                    fold_counts[f]+=1
                else:
                    evaluation_groups[bench][r['source_group']].add(uid)
                    source_group_by_id[uid] = r['source_group']
                    for h in pixels:
                        eval_images[bench][h].add(uid)
                if bench=='COMFORT':
                    comfort_angles[subset,r['source_group']].append(ref['rotation_deg'] % 360)
                    comfort_endpoints[subset] += int(ref['repeated_endpoint'])
                    comfort_scored[subset] += int(ref['answer_index'] is not None and not ref['repeated_endpoint'])
                if ref.get('pair_id'):
                    pairs[bench][ref['pair_id']].add((subset,r['image_sha256']))
                if bench=='3DSRBench':
                    pair_key = ref['source']+'/'+ref['flip_pair_id']
                    verify(flip_groups.setdefault(pair_key,r['source_group'])==r['source_group'],'flip source group')
                    flip[pair_key].add(ref['flipped'])
                    provenance[ref['source']]+=1
                    references[ref['source']][ref['original_image_url']].add(uid)
                    if ref['sympl_allocentric_subset']:
                        sympl[ref['sympl_category']]+=1
    verify(counts==upstream_counts(names),'source denominator mismatch: '+str(counts))
    for bench,n in ([('P5-CrossConsensus',121),('P5-312',312)] if 'legacy' in names else []):
        verify(len(pairs[bench])==n and all({x[0] for x in v}=={'body','screen'} and
               len({x[1] for x in v})==1 for v in pairs[bench].values()),'P5 pair mismatch')
    for (frame,group), angles in comfort_angles.items():
        verify(len(angles)==37 and len(set(angles))==36,'COMFORT rotation coverage: '+group)
    comfort = dict(trajectories_by_frame=Counter(f for f,g in comfort_angles),
                   repeated_endpoints=comfort_endpoints,scored_nonrepeated=comfort_scored)
    overlap = {}
    for b,pix in eval_images.items():
        hits = sorted(train & pix.keys())
        overlap[b] = dict(pixel_count=len(hits),pixel_sha256=hits,
                          exclude_ids=sorted({uid for h in hits for uid in pix[h]}))
    original_paths = [ASSETS/'raw/3DSRBench/coco_images.zip', ASSETS/'raw/HSSD/images.zip']
    originals_pending = bool(references) and not all(p.is_file() for p in original_paths)
    verify(not originals_pending or allow_pending_originals,'missing original 3DSRBench image archives')
    originals, original_pixels = original_3dsr_images(references,train) if references and not originals_pending else (None, set())
    original_intersections = {bench:len(pixels & original_pixels) for bench,pixels in groups.items()} if originals else None
    if originals:
        files['original_3dsr_images.jsonl'] = originals['sha256']
        entry = overlap['3DSRBench']
        entry['rendered_pixel_count'] = entry['pixel_count']
        for key in ('pixel_sha256','exclude_ids'):
            entry[key] = sorted(set(entry[key]) | set(originals[key]))
        entry['pixel_count'] = len(entry['pixel_sha256'])
    for bench, entry in overlap.items():
        exact_ids = entry['exclude_ids']
        linked_groups = {source_group_by_id[uid] for uid in exact_ids}
        entry['exact_pixel_ids'] = exact_ids
        entry['train_source_ids_by_pixel'] = {h:sorted(training_ids[h]) for h in entry['pixel_sha256']}
        entry['exclude_source_groups'] = sorted(linked_groups)
        entry['exclude_ids'] = sorted({uid for group in linked_groups for uid in evaluation_groups[bench][group]})
        excluded = set(entry['exclude_ids'])
        remaining = {h for h in train & eval_images[bench].keys() if eval_images[bench][h]-excluded}
        verify(not remaining and set(exact_ids)<=excluded,'train pixels remain after exclusions')
        entry['remaining_train_pixel_count_after_exclusions'] = len(remaining)
    return dict(counts=counts, comfort=comfort, original_3dsr_images=originals, original_3dsr_images_pending=originals_pending,
                original_3dsr_intersections=original_intersections, train_unique_pixels=len(train), folds=fold_counts,
                complete_flip_pairs=sum(v=={True,False} for v in flip.values()),
                unpaired_flip_groups=sum(len(v)==1 for v in flip.values()),sympl=sympl,
                source_counts_3dsr=provenance,p5_pairs={k:len(v) for k,v in pairs.items()},
                unique_pixels={k:len(v) for k,v in groups.items()},
                mirrorqa_split_pixel_overlap={a+' / '+b:sorted(mirror_splits[a]&mirror_splits[b])
                        for a,b in itertools.combinations(sorted(mirror_splits),2)},
                pairwise_pixels={a+' / '+b:len(groups[a]&groups[b]) for a,b in itertools.combinations(sorted(groups),2)},
                mirrorqa_train_overlap=overlap,files=files)


def publish(available=False):
    from v3_s0_fetch import SOURCES
    seal_path = REPORT/'seal.json'
    if seal_path.exists():
        seal = json.loads(seal_path.read_bytes())
        for root, field in [(REPORT,'reports'),(ASSETS,'manifests')]:
            for rel, expected in seal[field].items():
                verify(file_hash(root/rel)==expected,'sealed file digest changed: '+rel)
    lock = json.loads((REPORT/'protocol.json').read_bytes())['expected_hub_objects']
    names = [name for name in FILES if (ASSETS/'public_inputs'/(name+'.jsonl')).exists()] if available else FILES
    result = recount(names, allow_pending_originals=available)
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
        verify(set(receipt['files'])==set(lock[repo]),'snapshot membership: '+repo)
        for name, sha in receipt['files'].items():
            expected = lock[repo][name]
            verify((dest/name).stat().st_size==expected['size'],name)
            if not available:
                verify(file_hash(dest/name)==sha,'on-disk snapshot SHA-256: '+name)
            if expected.get('lfs'):
                verify(sha==expected['lfs']['sha256'],name)
        snapshots[repo] = dict(path=str(path),sha256=file_hash(path),**receipt)
    smoke = REPORT/'tool_3d_smoke.json'
    smoke_ok = False
    if smoke.exists():
        tool = json.loads(smoke.read_bytes())
        prob = tool['oa']['p_oa']
        verify(len(prob)==360 and all(math.isfinite(v) and v>=0 for v in prob),'azimuth distribution')
        verify(abs(sum(prob)-1)<1e-5,'azimuth normalization')
        entropy = -sum(v*math.log(v) for v in prob if v)
        verify(abs(entropy-tool['entropy_nats'])<1e-5,'entropy')
        obj, = tool['objects']
        verify(obj['n_inliers']>0 and len(obj['p'])==len(obj['sigma_p'])==3 and
               all(math.isfinite(x) for x in obj['p']) and obj['p'][2]>0 and
               all(math.isfinite(x) and x>=0 for x in obj['sigma_p']),'metric inliers')
        smoke_ok = (math.isfinite(tool['f_px']) and tool['f_px']>0 and
                    tool['fusion']['pose_joints']>0 and math.isfinite(tool['fusion']['mu_fuse']))
    tests = REPORT/'unittest.log'
    log = tests.read_text() if tests.exists() else ''
    match = re.search(r'Ran (\d+) tests .*?\n\s*OK(?:\n|$)',log,re.S)
    tested = int(match[1]) if match else 0
    complete = not pending and not result['pending_manifests'] and not result['original_3dsr_images_pending'] and smoke_ok and tested>=610
    status = dict(status='complete' if complete else 'in_progress',snapshots=snapshots,pending_snapshots=pending,
                  verified_manifests=list(names),pending_manifests=result['pending_manifests'],
                  global_pixel_audit_complete=not result['pending_manifests'] and not result['original_3dsr_images_pending'],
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
