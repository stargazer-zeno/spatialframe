"""Freeze original and mirrored image comparisons before P5 question authoring.

Usage: paper_p5_images.py RUN history|images. Builds an answer-blind index from
historical image ledgers; downloads a seeded, event-diversified reserve and
removes connected components touching any historical/near-duplicate image.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

from PIL import Image, ImageOps
import requests

from mirrorframe.expansion import dhash
from mirrorframe.io import sha256
from paper_p5_sources import AGENT, FAMILIES, load, plain, rank, rows, stamp, store

DATA = Path('data/annotations')
LEGACY = Path('/root/nas/MirrorReasoning/Dataset/images')
POOL = {'human2': 580, 'animal4': 600, 'animal2': 270}
THRESHOLD = 8


def fingerprint(im):
    return [f'{dhash(v):016x}' for v in (im, ImageOps.mirror(im))]


def history(run):
    base = Path('artifacts/audit/manifest.jsonl')
    fingerprints = DATA/'expansion_v1/image_fingerprints.jsonl'
    proto = load(fingerprints.parent/'protocol.json')
    assert sha256(base) == proto['source_manifest_sha256']
    assert sha256(fingerprints) == proto['artifact_sha256'][fingerprints.name]
    lookup = {r['sample_id']:r for r in rows(fingerprints)}
    known = {}
    files = {}
    def bind(path):
        files[str(path)] = sha256(path)
    for p in (base, fingerprints, fingerprints.parent/'protocol.json'):
        bind(p)
    for r in rows(base):
        fp = lookup[r['sample_id']]
        known[r['sha256']] = [fp['dhash'], fp['mirrored_dhash']]
    def add(path, expected):
        if expected in known:
            return
        if sha256(path) != expected:
            raise ValueError('historical pixels changed: '+str(path))
        with Image.open(path) as im:
            known[expected] = fingerprint(im)
    # Include the source bytes of historical duplicates removed from the clean split.
    dup = Path('data/mirrorqa_dedup_v1/dedup_decisions.csv')
    bind(dup)
    with dup.open() as f:
        for r in csv.DictReader(f):
            add(LEGACY/r['image'], r['sha256'])
    official = {}
    for area in ('native_final_review_v2', 'native_official_v3'):
        src = DATA/area/'sources.jsonl'
        bind(src)
        # Only the public ID and image hash leave this lookup.
        identities = {r['id']:r['image_sha256'] for r in rows(src)}
        for path in sorted(src.parent.glob('*_inputs.jsonl')):
            bind(path)
            inp = rows(path)
            for q in inp:
                add(Path(q['image']), identities[q['id']])
            official[f'{area}/{path.name}'] = len(inp)
    prev_ids, prev_groups, prev_days = set(), set(), set()
    extra = 0
    for directory in sorted(DATA.glob('pipeline_1k_sources_v*')):
        queue = directory/'frozen_candidates.jsonl'
        if queue.exists():
            bind(queue)
            for r in rows(queue):
                prev_ids.add(r['sample_id'])
                meta = r.get('imageinfo', {}).get('extmetadata', {})
                artist = plain(meta.get('Artist', {}).get('value', '')).casefold()
                from paper_p5_sources import capture_date
                date = capture_date(meta.get('DateTimeOriginal', {}).get('value', ''))
                if artist and date:
                    prev_days.add(date)
                    prev_groups.add('commons:'+artist+'|'+date)
        path = directory/'downloads.jsonl'
        if path.is_file():
            bind(path)
            for r in rows(path):
                prev_ids.add(r['sample_id'])
                if r['status'] == 'downloaded':
                    add(Path(r['path']), r['sha256'])
                    extra += 1
    out = dict(files=files, fingerprints=known, prior_ids=sorted(prev_ids), prior_groups=sorted(prev_groups),
               commons_dates=sorted(prev_days), official_input_rows=official, commons_download_records=extra,
               unknown_upstream_in_legacy=proto['unknown_upstream_sources'])
    store(run/'history.json', out)
    print('Historical unique hashes', len(known), 'official', official, flush=True)


def diversified(records, size):
    """Round-robin groups in a fixed order, then take the requested quota."""
    buckets = defaultdict(list)
    for rec in sorted(records, key=lambda r:rank(r['key'])):
        buckets[rec['group']].append(rec)
    ordered = sorted(buckets, key=rank)
    flattened = [buckets[g][n] for n in range(max(map(len,buckets.values()), default=0))
                 for g in ordered if n < len(buckets[g])]
    return flattened[:size]


def download(run, rec):
    key = rec['key']
    receipt = run/'download'/f'{key}.json'
    if receipt.exists():
        previous = load(receipt)
        if previous['status'] == 'ok' and sha256(run/previous['image']) != previous['sha256']:
            raise ValueError('changed cached image')
        return previous
    headers = {'User-Agent': AGENT}
    for attempt in range(3):
        try:
            response = requests.get(rec['image_url'], headers=headers, timeout=(10, 35), stream=True)
            with response:
                response.raise_for_status()
                if urlparse(response.url).hostname not in ('upload.wikimedia.org','thumb.wikimedia.org',
                                                          'inaturalist-open-data.s3.amazonaws.com'):
                    raise ValueError('unexpected image host')
                data = bytearray()
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > 16_000_000:
                        raise ValueError('image exceeds bound')
            original = hashlib.sha256(data).hexdigest()
            with Image.open(io.BytesIO(data)) as im:
                if min(im.size) < 220 or im.width * im.height > 40_000_000:
                    raise ValueError('unsuitable dimensions')
                frame = ImageOps.exif_transpose(im).convert('RGB')
                frame.thumbnail((1024,1024), Image.Resampling.LANCZOS)
                frame.info.clear()
                path = Path('pixels')/(rank(key)[:24]+'.jpg')
                (run/path).parent.mkdir(exist_ok=True)
                tmp = (run/path).with_suffix('.tmp')
                frame.save(tmp, format='JPEG', quality=95, subsampling=0)
                os.replace(tmp, run/path)
                size = list(frame.size)
            with Image.open(run/path) as final:
                fp = fingerprint(final)
            result = dict(key=key,status='ok',image=str(path),sha256=sha256(run/path),received_sha256=original,
                          size=size,fingerprint=fp,downloaded=stamp(),derivative='provider view, EXIF orientation, RGB JPEG, max 1024 edge')
            break
        except (requests.RequestException, ValueError, OSError) as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            if attempt < 2 and (status in (429, 500, 502, 503, 504) or isinstance(exc, requests.ConnectionError)):
                time.sleep(5 * (attempt+1))
                continue
            result = dict(key=key, status='unavailable', error=type(exc).__name__, http=status)
            break
    store(receipt, result)
    return result


def components(downloads, old):
    """Exclude full transitive clusters linked to history, keep one per new-only cluster."""
    historical = [(k, int(v[0],16), int(v[1],16)) for k,v in old.items()]
    clusters = {r['key']:r['key'] for r in downloads}
    def root(k):
        while k != clusters[k]:
            clusters[k] = clusters[clusters[k]]
            k = clusters[k]
        return k
    seen = []
    blocked = set()
    edges = []
    for r in downloads:
        key = r['key']
        a,b = (int(v,16) for v in r['fingerprint'])
        for digest, left, right in historical:
            distance = min((a^left).bit_count(),(b^left).bit_count(),(a^right).bit_count(),(b^right).bit_count())
            if digest in (r['sha256'],r['received_sha256']) or distance <= THRESHOLD:
                edges.append([key,'historical:'+digest,distance])
                blocked.add(key)
        for other,x,y,digest in seen:
            distance = min((a^x).bit_count(),(a^y).bit_count(),(b^x).bit_count(),(b^y).bit_count())
            if distance <= THRESHOLD or digest == r['sha256']:
                clusters[root(key)] = root(other)
                edges.append([key,other,distance])
        seen.append((key,a,b,r['sha256']))
    historical_roots = {root(k) for k in blocked}
    accepted = set()
    represented = set()
    for rec in downloads:
        group = root(rec['key'])
        if group not in historical_roots and group not in represented:
            accepted.add(rec['key'])
        represented.add(group)
    return accepted, edges


def images(run):
    config = dict(pool=POOL, threshold=THRESHOLD, source_seal=sha256(run/'source_seal.json'),
                  history_sha256=sha256(run/'history.json'), worker=sha256(__file__))
    settings = run/'image_protocol.json'
    if settings.exists() and load(settings) != config:
        raise ValueError('download protocol changed')
    if not settings.exists():
        store(settings, config)
    old = load(run/'history.json')
    assert sha256(run/'source_queue.json') == load(run/'source_seal.json')['queue']
    queue = load(run/'source_queue.json')
    banned = set(old['prior_ids'])
    days = set(old['commons_dates'])
    groups = set(old['prior_groups'])
    possible = [r for r in queue if r['key'] not in banned and r['group'] not in groups
                and not (r['provider']=='Wikimedia Commons' and r['capture_date'] in days)]
    pool = [r for k,n in POOL.items() for r in diversified([r for r in possible if r['family']==k], n)]
    with ThreadPoolExecutor(max_workers=3) as ex:
        frozen = []
        for i,r in enumerate(ex.map(lambda v:download(run,v),pool)):
            frozen.append(r)
            if i % 100 == 0:
                print('received',i, flush=True)
    usable = [r for r in frozen if r['status']=='ok']
    accepted, edges = components(usable, old['fingerprints'])
    lookup = {r['key']:r for r in usable}
    filtered = [dict(r, **{k:v for k,v in lookup[r['key']].items() if k!='key'})
                for r in pool if r['key'] in accepted]
    store(run/'image_edges.json', edges)
    store(run/'author_queue.json', filtered)
    store(run/'image_seal.json', dict(config=sha256(settings), queue=sha256(run/'author_queue.json'),
          edges=sha256(run/'image_edges.json'), metadata=len(queue), prior_metadata_excluded=len(queue)-len(possible),
          sampled=len(pool), successful=len(usable), screened=len(filtered), families=dict(Counter(r['family'] for r in filtered)),
          groups=len({r['group'] for r in filtered}), failed_downloads=[r for r in frozen if r['status']!='ok']))


if __name__ == '__main__':
    run = Path(sys.argv[1])
    {'history': history, 'images': images}[sys.argv[2]](run)
