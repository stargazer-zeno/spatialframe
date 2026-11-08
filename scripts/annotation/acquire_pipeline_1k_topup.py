"""Acquire a second answer-blind Commons queue for the remaining training quota.

Usage: PYTHONPATH=src python scripts/annotation/acquire_pipeline_1k_topup.py --out DIR
Inputs: fixed topic queries and prior source IDs/attempts. Outputs: frozen
remaining queue, metadata, unmarked images, successes and failures. No retries
of previous failures and no labels are invented; stops on HTTP 429.
"""
import argparse
from datetime import datetime, timezone
import json
import random
from pathlib import Path
import socket
import time
import urllib.error
import urllib.parse
from PIL import Image
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from acquire_pipeline_1k_thumbnails import get
from acquire_pipeline_1k_sources import eligible

TOPICS = ["violin player", "cello player", "bass guitarist", "acoustic guitarist", "recurve archery", "baseball catcher"]


def remaining_rows(rows,previous):
    """Retain original order, excluding both successful and failed old attempts."""
    attempted={r['sample_id'] for r in previous}
    return [r for r in rows if r['sample_id'] not in attempted]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);args=p.parse_args()
    source=Path('data/annotations/pipeline_1k_sources_v1/frozen_candidates.jsonl')
    prior_paths=[Path('data/annotations/pipeline_1k_sources_'+v+'/downloads.jsonl') for v in ('v2','v3')]
    old=[r for path in prior_paths for r in read_jsonl(path)]
    prior_ids={r['sample_id'] for r in read_jsonl(source)}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);(out/'images').mkdir()
    config=dict(previous_queue=str(source),previous_queue_sha256=sha256(source),prior_attempts={str(p):sha256(p) for p in prior_paths},topics=TOPICS,per_topic=25,target_successes=80,source_sha256_script=sha256(__file__),helper_sha256=sha256(Path(__file__).with_name('acquire_pipeline_1k_thumbnails.py')),license_helper_sha256=sha256(Path(__file__).with_name('acquire_pipeline_1k_sources.py')),width=960,host=socket.gethostname(),pid=__import__('os').getpid(),utc=datetime.now(timezone.utc).isoformat(),seed=20260920,original_resolution=False,accepted=0,evidence_verified=False,selection='fixed topics and license/size filters, exclude all previous IDs including failures, then seed shuffle; no answer/model performance selection')
    write_json(out/'config.json',config);(out/'runner_source.py').write_bytes(Path(__file__).read_bytes())
    found={};rejected=[]
    for n,topic in enumerate(TOPICS):
        query=dict(action='query',format='json',generator='search',gsrsearch=topic+' filetype:bitmap',gsrnamespace=6,gsrlimit=25,prop='imageinfo',iiprop='url|extmetadata|size|mime|sha1|timestamp')
        raw=out/f'search_{n:02d}.json'
        try:
            raw.write_bytes(get('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(query)))
            response=json.loads(raw.read_text())
            if 'error' in response:raise ValueError(response['error'])
        except Exception as exc:
            write_json(out/'summary.json',dict(status='search_failed_queue_not_frozen',failed_topic=topic,error=type(exc).__name__+': '+str(exc),accepted=0))
            raise
        for page in response.get('query',{}).get('pages',{}).values():
            info=page.get('imageinfo',[{}])[0];sid='commons_'+str(page['pageid'])
            if sid in prior_ids or not eligible(info):
                rejected.append(dict(sample_id=sid,title=page['title'],topic=topic,reason='previous_source_id' if sid in prior_ids else 'unsupported_license_attribution_type_size_dimensions'));continue
            if sid not in found:found[sid]=dict(sample_id=sid,pageid=page['pageid'],title=page['title'],topic=topic,source_page=info['descriptionurl'],imageinfo=info,metadata_snapshot=str(raw),metadata_sha256=sha256(raw),accepted=False,evidence_verified=False)
        print('SEARCH',n+1,'ELIGIBLE',len(found),flush=True);time.sleep(2)
    rows=sorted(found.values(),key=lambda r:r['pageid']);random.Random(20260920).shuffle(rows)
    start_rank=max(r['candidate_rank'] for r in read_jsonl(source))
    for n,r in enumerate(rows,1):r['candidate_rank']=start_rank+n
    write_jsonl(out/'frozen_candidates.jsonl',rows);write_jsonl(out/'metadata_rejections.jsonl',rejected)
    config.update(queue_sha256=sha256(out/'frozen_candidates.jsonl'),queue_count=len(rows));write_json(out/'config.json',config)
    records=[];seen={r['sha256'] for r in old if r['status']=='downloaded'};stopped=False
    for row in rows:
        if sum(r['status']=='downloaded' for r in records)>=config['target_successes']:break
        sid=row['sample_id'];record=dict(sample_id=sid,candidate_rank=row['candidate_rank'],source_page=row['source_page'],utc=datetime.now(timezone.utc).isoformat(),accepted=False)
        try:
            url='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',format='json',pageids=row['pageid'],prop='imageinfo',iiprop='url|size|sha1|mime',iiurlwidth=960))
            raw=get(url);mp=out/(sid+'_thumbnail_metadata.json');mp.write_bytes(raw)
            info=json.loads(raw)['query']['pages'][str(row['pageid'])]['imageinfo'][0]
            if info['sha1']!=row['imageinfo']['sha1']:raise ValueError('source revision drift')
            image_url=info.get('thumburl')
            if not image_url:raise ValueError('no standard thumbnail')
            data=get(image_url);path=out/'images'/(sid+'.jpg');path.write_bytes(data)
            record['attempted_path']=str(path.resolve())
            with Image.open(path) as im:
                im.load();w,h=im.size
                if (w,h)!=(info['thumbwidth'],info['thumbheight']):raise ValueError('thumbnail dimensions mismatch')
                if im.format!='JPEG':
                    new=path.with_suffix('.png');path.rename(new);path=new
            digest=sha256(path)
            if digest in seen:raise ValueError('duplicate image bytes across acquisition batches')
            seen.add(digest)
            record.update(status='downloaded',path=str(path.resolve()),sha256=digest,width=w,height=h,image_url=image_url,metadata_sha256=sha256(mp),original_sha1=info['sha1'],original_resolution=False)
        except Exception as exc:
            record.update(status='failed',error=type(exc).__name__+': '+str(exc))
            if isinstance(exc,urllib.error.HTTPError) and exc.code==429:stopped=True
        records.append(record);write_jsonl(out/'downloads.jsonl',records)
        print('DOWNLOAD',row['candidate_rank'],record['status'],sum(r['status']=='downloaded' for r in records),flush=True)
        if stopped:break
        time.sleep(2)
    write_json(out/'summary.json',dict(status='stopped_on_rate_limit' if stopped else 'acquisition_finished_annotation_pending',attempted=len(records),downloaded=sum(r['status']=='downloaded' for r in records),failed=sum(r['status']=='failed' for r in records),queue_total=len(rows),accepted=0,evidence_verified=False,config=config))
    print('COMPLETE',len(records),flush=True)


if __name__=='__main__':main()
