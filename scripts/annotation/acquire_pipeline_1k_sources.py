"""Acquire a frozen, answer-blind Commons candidate queue with attribution.

Usage: PYTHONPATH=src python scripts/annotation/acquire_pipeline_1k_sources.py --out DIR
Inputs: ten fixed topic searches, explicit per-file license metadata. Outputs:
raw API responses, seed-ordered metadata, original images, hashes and failures.
Downloaded images are unaccepted candidates, never supervised labels.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
import urllib.parse
import urllib.request

from PIL import Image
from mirrorframe.io import sha256, read_jsonl, write_json, write_jsonl

API='https://commons.wikimedia.org/w/api.php'
TOPICS=['tennis serve', 'badminton player', 'archery archer', 'fencing lunge',
        'volleyball serve', 'baseball pitching', 'javelin throw', 'handball shooting',
        'basketball shooting', 'person playing guitar']
AGENT='SpatialFrameResearch/1.0 (noncommercial image provenance research)'


def eligible(info):
    """Require explicit supported license, usable raster dimensions and attribution."""
    meta=info.get('extmetadata',{})
    license=meta.get('LicenseShortName',{}).get('value','')
    url=meta.get('LicenseUrl',{}).get('value','')
    allowed=(license.startswith(('CC BY ', 'CC BY-SA ')) and
             url.startswith(('https://creativecommons.org/licenses/by/', 'https://creativecommons.org/licenses/by-sa/',
                             'http://creativecommons.org/licenses/by/', 'http://creativecommons.org/licenses/by-sa/')))
    allowed=allowed or (license in ('CC0','Public domain') and
                        ('creativecommons.org/publicdomain/' in url or license=='Public domain'))
    return bool(allowed and meta.get('Artist',{}).get('value') and
                info.get('mime') in ('image/jpeg','image/png') and
                min(info.get('width',0),info.get('height',0))>=400 and
                0<info.get('size',0)<=16_000_000 and
                urllib.parse.urlparse(info.get('url','')).hostname=='upload.wikimedia.org')


def fetch(url, limit):
    req=urllib.request.Request(url,headers={'User-Agent':AGENT})
    with urllib.request.urlopen(req,timeout=45) as response:
        if urllib.parse.urlparse(response.url).hostname not in ('commons.wikimedia.org','upload.wikimedia.org'):
            raise ValueError('unexpected redirect host')
        data=response.read(limit+1)
        if len(data)>limit:raise ValueError('response exceeds bound')
        return data


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir(exist_ok=True)
    config=dict(seed=20260920,topics=TOPICS,per_topic=25,target_downloads=160,
                script_sha256=sha256(__file__),accepted=False,evidence_verified=False,
                selection='fixed topics, metadata/license filters, page-ID dedup then seeded shuffle; no model outcomes',
                original_images=True,source='Wikimedia Commons',license_policy='explicit CC BY/CC BY-SA/CC0/Public domain plus attribution')
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('resume configuration mismatch')
    write_json(cp,config)
    queue=out/'frozen_candidates.jsonl'
    if not queue.exists():
        found={};rejected=[]
        for n,topic in enumerate(TOPICS):
            raw=out/f'search_{n:02d}.json'
            if not raw.exists():
                query=dict(action='query',format='json',generator='search',gsrsearch=topic+' filetype:bitmap',
                           gsrnamespace=6,gsrlimit=25,prop='imageinfo',iiprop='url|extmetadata|size|mime|sha1|timestamp')
                raw.write_bytes(fetch(API+'?'+urllib.parse.urlencode(query),4_000_000));time.sleep(1)
            response=json.loads(raw.read_text())
            if 'error' in response:raise ValueError(response['error'])
            for page in response.get('query',{}).get('pages',{}).values():
                info=page.get('imageinfo',[{}])[0]
                if not eligible(info):
                    rejected.append(dict(pageid=page['pageid'],title=page['title'],topic=topic,reason='unsupported license/attribution/type/size/dimensions'));continue
                sid='commons_'+str(page['pageid'])
                if sid not in found:
                    found[sid]=dict(sample_id=sid,pageid=page['pageid'],title=page['title'],topic=topic,
                        source_page=info['descriptionurl'],imageinfo=info,metadata_snapshot=str(raw),metadata_sha256=sha256(raw),accepted=False,evidence_verified=False)
            print('SEARCH',n+1,'ELIGIBLE',len(found),flush=True)
        ordered=sorted(found.values(),key=lambda x:x['pageid']);random.Random(20260920).shuffle(ordered)
        for n,row in enumerate(ordered,1):row['candidate_rank']=n
        write_jsonl(out/'metadata_rejections.jsonl',rejected);write_jsonl(queue,ordered)
    rows=read_jsonl(queue);log=out/'downloads.jsonl';done=read_jsonl(log) if log.exists() else []
    completed={r['sample_id'] for r in done};seen={r['sha256'] for r in done if r['status']=='downloaded'}
    for row in rows:
        if sum(r['status']=='downloaded' for r in done)>=160:break
        if row['sample_id'] in completed:continue
        record=dict(sample_id=row['sample_id'],candidate_rank=row['candidate_rank'],utc=datetime.now(timezone.utc).isoformat())
        try:
            info=row['imageinfo'];path=out/'images'/(row['sample_id']+('.jpg' if info['mime']=='image/jpeg' else '.png'))
            data=fetch(info['url'],16_000_000)
            if len(data)!=info['size']:raise ValueError('original byte size differs from frozen metadata')
            original_sha1=hashlib.sha1(data).hexdigest()
            if info.get('sha1') and original_sha1!=info['sha1']:raise ValueError('original SHA1 differs from frozen metadata')
            digest=hashlib.sha256(data).hexdigest()
            if digest in seen:raise ValueError('duplicate downloaded bytes')
            path.write_bytes(data)
            with Image.open(path) as im:
                im.load()
                if im.size!=(info['width'],info['height']):raise ValueError('dimension mismatch')
            record.update(status='downloaded',path=str(path.resolve()),sha256=digest,sha1=original_sha1,width=info['width'],height=info['height'],accepted=False)
            seen.add(digest)
        except Exception as exc:
            record.update(status='failed',error=type(exc).__name__+': '+str(exc))
        done.append(record);write_jsonl(log,done)
        print('DOWNLOAD',row['candidate_rank'],record['status'],sum(r['status']=='downloaded' for r in done),flush=True)
        time.sleep(1)
    write_json(out/'summary.json',dict(status='acquisition_finished_annotation_pending',frozen=len(rows),downloaded=sum(r['status']=='downloaded' for r in done),failed=sum(r['status']=='failed' for r in done),queue_sha256=sha256(queue),downloads_sha256=sha256(log) if log.exists() else None,accepted=0,evidence_verified=False))


if __name__=='__main__':main()
