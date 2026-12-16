"""Build versioned local S0 public and sealed JSONL from verified releases.

Run python scripts/v3_s0_setup.py NAME after v3_s0_fetch.py. Encoded images
are copied into an opaque content-addressed store. Original keys live in gold.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path('/root/nas/datasets/spatial_benchmarks_v3/v1')
RAW = ASSETS/'raw'
R0 = ROOT/'reports/v2_r0_readiness'
OLD = ROOT.parent/'ag-agent-paper-v1'
SYMPL = {'orientation_on_the_left':'left/right', 'orientation_in_front_of':'visibility',
         'multi_object_facing':'facing'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path, expected=None):
    data = path.read_bytes()
    if expected and digest(data) != expected:
        raise ValueError(f'source digest mismatch {path}')
    return json.loads(data)


def opaque(value):
    return digest(str(value).encode())


def image_asset(data, expected=None):
    if isinstance(data, Path):
        data = data.read_bytes()
    key = digest(data)
    if expected and key != expected:
        raise ValueError('source image hash mismatch')
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        ext = im.format.lower()
    rel = Path('images')/key[:2]/f'{key}.{ext}'
    path = ASSETS/rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(data)
        Path(stream.name).replace(path)
    return dict(image=str(rel), image_sha256=key)


def record(bench, subset, key, question, options, image, group, answer, extra=(), **meta):
    uid = opaque(f'{bench}|{subset}|{key}')
    row = dict(id=uid, benchmark=bench, subset=subset, **image, extra_images=list(extra),
               question=question, options=options, source_group=opaque(group))
    return row, dict(id=uid, source_id=key, answer_index=answer, **meta)


def letter(value):
    return ord(value.strip('()'))-65


def legacy():
    seal = load(R0/'seal.json','65d88345b502ed724d2774f4d80fc1efb71cdc0c313a5bb3b773ba59c17c188a')
    upstream = {name:load(R0/name, sha) for name,sha in seal.items()}
    folds = {r['id']:r for r in upstream['train_5fold.json']}
    cfg = upstream['protocol.json']
    split_info = load(ROOT/'reports/paper_p0_readiness/P0_readiness.json')['splits']
    for split in ('train','dev','test'):
        rows = load(Path(cfg['official'])/(split+'.json'),split_info[split]['sha256'])
        prefix = 'val' if split=='dev' else split
        source = ROOT/'data/annotations'/('native_final_review_v2' if split=='train' else 'native_official_v3')
        path = source/(prefix+'_gold.jsonl')
        data = path.read_bytes()
        if digest(data) != load(source/'manifest.json')['outputs'][path.name]:
            raise ValueError(path)
        labels = {r['id']:r for r in map(json.loads,data.splitlines())}
        for r in rows:
            key = r['id']
            meta = {}
            if split=='train':
                f = folds[key]
                if any(f[k]!=r[k] for k in ('source_group','image_sha256')):
                    raise ValueError(key)
                meta['fold'] = f['fold']
            yield record('MirrorQA',split,key,r['question'],r['options'],
                         image_asset(Path(r['image']),r['image_sha256']),r['source_group'],
                         letter(labels[key]['answer']), **meta)
    pairmap = {r['body_id']:r['source_id'] for r in upstream['p5_cross_consensus_pairs.json']['records']}
    pairmap.update({r['screen_id']:r['source_id'] for r in upstream['p5_cross_consensus_pairs.json']['records']})
    for frame in ('body','screen'):
        for r in upstream[f'p5_cross_consensus_{frame}.json']['records']:
            yield record('P5-CrossConsensus',frame,r['id'],r['question'],r['options'],
                         image_asset(Path(cfg['collection'])/r['image'],r['image_sha256']),r['source_group'],
                         [o.lower().strip() for o in r['options']].index(r['answer']),
                         pair_id=pairmap.get(r['id']),label_provenance=r['label_provenance'],evidence_verified=False)
    from v2_r5_collect_and_forward import PRE, PRE_SHA
    audit = load(PRE/'audit.json',PRE_SHA)
    groups = {r['key']:r['proposed_cluster'] for r in load(PRE/'metadata_group_proposal.json',audit['proposal_sha256'])}
    for pair in load(ROOT/'reports/paper_p5_gemini_only/pairs.json',audit['source_pairs']):
        for frame in ('body','screen'):
            r = pair[frame]
            yield record('P5-312',frame,r['id'],r['question'],r['options'],
                         image_asset(OLD/r['image'],r['image_sha256']),groups[pair['pair_id']],
                         letter(r['choice']),pair_id=pair['pair_id'],label_provenance='gemini_only',evidence_verified=False)


def parquet_rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
        yield from batch.to_pylist()


def blink():
    for task in ('Multi-view_Reasoning','Relative_Depth','Spatial_Relation'):
        path = RAW/'BLINK'/task/'val-00000-of-00001.parquet'
        for r in parquet_rows(path):
            images = [image_asset(r[k]['bytes']) for k in ('image_1','image_2','image_3','image_4') if r[k]]
            yield record('BLINK',task,r['idx'],r['question'],r['choices'],images[0],
                         images[0]['image_sha256'],letter(r['answer']),extra=images[1:])


def cvbench():
    for split in ('2d','3d'):
        for r in parquet_rows(RAW/'CV-Bench'/f'test_{split}.parquet'):
            if r['task']=='Count':
                continue
            yield record('CV-Bench',r['task'],r['idx'],r['question'],r['choices'],image_asset(r['image']['bytes']),
                         f"{r['source_dataset']}/{r['source_filename']}",letter(r['answer']),source=r['source'])


def threed():
    csv.field_size_limit(sys.maxsize)
    for split, name in [('3DSRBench','3dsrbench_v1'),('HSSD','3dsrbench_synthetic')]:
        viewpoints = {}
        if split=='HSSD':
            table = pq.read_table(RAW/split/'data/test-00000-of-00001.parquet',columns=['qid','viewpoint','image_url'])
            viewpoints = {r['qid']:r for r in table.to_pylist()}
        with (RAW/split/(name+'_vlmevalkit.tsv')).open(newline='') as stream:
            refs = {}
            for r in csv.DictReader(stream,delimiter='\t'):
                key = r['index']
                im = refs.get(r['image'])
                if im is None:
                    im = image_asset(base64.b64decode(r['image'],validate=True))
                refs[key] = im
                cat = r['category']
                opts = [r[k] for k in 'ABCD' if r[k]]
                group = r['image_url']
                if split=='HSSD':
                    group = 'HSSD/'+Path(group).stem.rsplit('_',1)[0]
                yield record('3DSRBench',cat,split+'/'+key,r['question'],opts,im,group,letter(r['answer']),
                             source=split,image_source=r['image_source'],image_url=r['image_url'],
                             viewpoint=viewpoints[key]['viewpoint'] if split=='HSSD' else None,
                             original_image_url=viewpoints[key]['image_url'] if split=='HSSD' else group,
                             flip_pair_id=key.removesuffix('-flip'), flipped=key.endswith('-flip'),
                             sympl_allocentric_subset=cat in SYMPL and split=='3DSRBench',
                             sympl_category=SYMPL.get(cat) if split=='3DSRBench' else None)


def comfort():
    shapes = {'Sphere':'sphere','SmoothCube_v2':'cube','SmoothCylinder':'cylinder','FatCylinder':'cylinder',
              'car_sedan':'car','bicycle_mountain':'bicycle','Sophia':'woman'}
    relations = {'behind':'behind','infrontof':'in front of','totheleft':'to the left of','totheright':'to the right of'}
    for stem in ('comfort_ball','comfort_car_ref_facing_left','comfort_car_ref_facing_right'):
        with ZipFile(RAW/'COMFORT'/(stem+'.zip')) as archive:
            for path in sorted(archive.namelist()):
                if not path.endswith('/config.json') or '__MACOSX' in path:
                    continue
                cfg = json.loads(archive.read(path))
                rel = cfg['relation']
                if cfg['path_type']!='rotate' or rel not in relations:
                    raise ValueError(f'unsupported COMFORT config {path}')
                def noun(role):
                    raw = cfg[role+'_shape']
                    name = shapes.get(raw,raw.lower())
                    return (cfg[role+'_color']+' '+name) if stem=='comfort_ball' else name
                obj, ref = noun('var'),noun('ref')
                group = stem+'/'+path.rsplit('/',1)[0]
                frames = [('camera',"the camera",180 if rel in ('behind','infrontof') else 0)]
                if stem!='comfort_ball':
                    frames += [('addressee',"the woman",270 if rel in ('behind','infrontof') else 90),
                               ('intrinsic','the '+ref,270 if stem.endswith('left') else 90),
                               ('unspecified',None,None)]
                for filename, angle in cfg['mapping'].items():
                    im = image_asset(archive.read(str(Path(path).parent/filename)))
                    for frame,viewer,shift in frames:
                        prefix = f"From {viewer}'s viewpoint, is" if viewer else 'Is'
                        q = f'{prefix} the {obj} {relations[rel]} the {ref}?'
                        # Official accuracy excludes the repeated endpoint. Unspecified viewpoint is ambiguous.
                        answer = None if shift is None else int(math.cos(math.radians(angle+shift))<=1e-10)
                        yield record('COMFORT',frame,group+'/'+filename,q,['Yes','No'],im,group,answer,
                                     rotation_deg=angle, trajectory=group, release=stem,
                                     repeated_endpoint=int(Path(filename).stem)==36,
                                     ambiguous_reference=viewer is None)


GENERATORS = {'legacy':legacy,'BLINK':blink,'CV-Bench':cvbench,'3DSRBench':threed,'COMFORT':comfort}


def build(name):
    outputs = [ASSETS/folder/(name+'.jsonl') for folder in ('public_inputs','sealed_gold')]
    audit = ROOT/'reports/v3_s0_readiness/independent_recount.json'
    if audit.exists() and all(p.exists() for p in outputs):
        recorded = load(audit)['files']
        keys = [str(p.relative_to(ASSETS)) for p in outputs]
        if all(k in recorded for k in keys):
            if any(digest(p.read_bytes())!=recorded[k] for p,k in zip(outputs,keys)):
                raise ValueError('published manifest digest changed: '+name)
            return
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ASSETS) as tmp:
        pending = [Path(tmp)/p.parent.name for p in outputs]
        with pending[0].open('w') as public, pending[1].open('w') as private:
            for row, gold in GENERATORS[name]():
                for stream,item in ((public,row),(private,gold)):
                    stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
        # A crash between the two renames is recoverable without replacing a published file.
        for src,dest in zip(pending,outputs):
            if dest.exists() and src.read_bytes()!=dest.read_bytes():
                raise ValueError('incomplete release conflicts with source: '+str(dest))
        for src,dest in zip(pending,outputs):
            if not dest.exists():
                src.rename(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=GENERATORS)
    build(parser.parse_args().name)
