"""Index historical photos to quarantine overlaps. Run with an unused destination JSON.

Reads legacy MirrorQA hashes, v3 public image manifests, original COCO frames,
and CV-Bench provenance. Does not use any question answers or model outputs.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image, ImageOps

OLD = Path('/root/nas/datasets/spatial_benchmarks_v3/v1')
ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(image):
    pixels = image.convert('L').resize((9,8)).tobytes()
    val = 0
    for i in range(72):
        if i % 9 < 8:
            val = val*2 + int(pixels[i]>pixels[i+1])
    return val


def describe(data,expected):
    if digest(data)!=expected:
        raise ValueError(expected)
    with Image.open(io.BytesIO(data)) as im:
        return [fingerprint(im),fingerprint(ImageOps.mirror(im))]


def historical():
    old = {}
    for r in map(json.loads,(ROOT/'data/annotations/expansion_v1/image_fingerprints.jsonl').open()):
        old[r['sample_id']]=[int(r[k],16) for k in ('dhash','mirrored_dhash')]
    if len(old)!=5470:
        raise ValueError('incomplete historical corpus')
    assets={}
    for path in sorted((OLD/'public_inputs').glob('*.jsonl')):
        for r in map(json.loads,path.open()):
            for im in [r,*r['extra_images']]:
                assets[im['image_sha256']] = im['image']
    def load(key):
        return describe((OLD/assets[key]).read_bytes(),key)
    with ThreadPoolExecutor(10) as ex:
        for i,(key,values) in enumerate(zip(assets,ex.map(load,assets)),1):
            old[key]=values
            if i%2000==0:
                print('decoded',i,flush=True)
    ids=set()
    with ZipFile(OLD/'raw/3DSRBench/coco_images.zip') as z:
        for row in map(json.loads,(OLD/'original_3dsr_images.jsonl').open()):
            if row['archive'] != 'coco_images.zip':  # HSSD renders are not COCO photographs.
                continue
            ids.add(int(Path(row['member']).stem))
            if row['sha256'] not in old:
                old[row['sha256']]=describe(z.read(row['member']),row['sha256'])
    for row in map(json.loads,(OLD/'raw/CV-Bench/test_2d.jsonl').open()):
        if row['source']=='COCO':
            ids.add(int(Path(row['source_filename']).stem))
    exact={r['sha256'] for r in csv.DictReader((ROOT/'data/mirrorqa_dedup_v1/dedup_decisions.csv').open())}
    return dict(hashes=old,legacy_sha=sorted(exact),coco_ids=sorted(ids),assets=len(assets))


if __name__=='__main__':
    content=historical()
    with Path(sys.argv[1]).open('x') as f:
        json.dump(content,f)
    print('history',len(content['hashes']),len(content['coco_ids']))
