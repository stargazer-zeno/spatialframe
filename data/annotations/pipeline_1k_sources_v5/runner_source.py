"""Download only untouched frozen Commons candidates into a separate batch.

Usage: PYTHONPATH=src python scripts/annotation/acquire_pipeline_1k_topup_remaining.py --out DIR
Inputs: original frozen queue and previous thumbnail attempts. Outputs: frozen
remaining queue, metadata, unmarked images, successes and failures. No retries
of previous failures and no labels are invented; stops on HTTP 429.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import time
import urllib.error
import urllib.parse
from PIL import Image
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from acquire_pipeline_1k_thumbnails import get


def remaining_rows(rows,previous):
    """Retain original order, excluding both successful and failed old attempts."""
    attempted={r['sample_id'] for r in previous}
    return [r for r in rows if r['sample_id'] not in attempted]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);args=p.parse_args()
    source=Path('data/annotations/pipeline_1k_sources_v4/frozen_candidates.jsonl');prior=Path('data/annotations/pipeline_1k_sources_v4/downloads.jsonl')
    old=read_jsonl(prior);rows=remaining_rows(read_jsonl(source),old)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);(out/'images').mkdir()
    write_jsonl(out/'frozen_candidates.jsonl',rows)
    config=dict(source=str(source),source_sha256=sha256(source),previous_attempts=str(prior),previous_sha256=sha256(prior),queue_sha256=sha256(out/'frozen_candidates.jsonl'),queue_count=len(rows),source_sha256_script=sha256(__file__),helper_sha256=sha256(Path(__file__).with_name('acquire_pipeline_1k_thumbnails.py')),width=960,host=socket.gethostname(),pid=__import__('os').getpid(),utc=datetime.now(timezone.utc).isoformat(),seed=20260920,original_resolution=False,accepted=0,evidence_verified=False)
    write_json(out/'config.json',config);(out/'runner_source.py').write_bytes(Path(__file__).read_bytes())
    prior_extra=[Path('data/annotations/pipeline_1k_sources_'+v+'/downloads.jsonl') for v in ('v2','v3')]
    config['earlier_downloads_sha256']={str(p):sha256(p) for p in prior_extra};write_json(out/'config.json',config)
    earlier=[r for p in prior_extra for r in read_jsonl(p)]
    records=[];seen={r['sha256'] for r in old+earlier if r['status']=='downloaded'};stopped=False
    for row in rows:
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
