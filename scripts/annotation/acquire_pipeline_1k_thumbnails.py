"""Fetch documented 960px Commons variants from an already frozen source queue.

Usage: PYTHONPATH=src python scripts/annotation/acquire_pipeline_1k_thumbnails.py --out DIR
Preserves original acquisition failures. Saves API thumbnail metadata, decoded
unmarked images and hashes; does not call resized images original-resolution.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256


def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'SpatialFrameResearch/1.0 (https://github.com/stargazer-zeno/spatialframe; research dataset curation)'})
    with urllib.request.urlopen(req,timeout=45) as r:
        if urllib.parse.urlparse(r.url).hostname not in ('commons.wikimedia.org','upload.wikimedia.org','thumb.wikimedia.org'):raise ValueError('unexpected response host')
        data=r.read(16_000_001)
        if len(data)>16_000_000:raise ValueError('size bound')
        return data


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);(out/'images').mkdir()
    source=Path('data/annotations/pipeline_1k_sources_v1/frozen_candidates.jsonl');rows=read_jsonl(source)
    config=dict(source=str(source),source_sha256=sha256(source),script_sha256=sha256(__file__),width=960,
        standard_size_reference='https://www.mediawiki.org/wiki/Common_thumbnail_sizes/en',
        reason='Original endpoint returned 429 and explicitly recommended standard thumbnails; old records preserved',
        resized_unmarked_source=True,original_resolution=False,target=160,accepted=0,evidence_verified=False)
    write_json(out/'config.json',config);downloads=[];stopped=False;seen=set()
    for row in rows:
        if sum(r['status']=='downloaded' for r in downloads)>=160:break
        sid=row['sample_id'];record=dict(sample_id=sid,candidate_rank=row['candidate_rank'],source_page=row['source_page'],utc=datetime.now(timezone.utc).isoformat(),accepted=False)
        try:
            url='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',format='json',pageids=row['pageid'],prop='imageinfo',iiprop='url|size|sha1|mime',iiurlwidth=960))
            raw=get(url);mp=out/(sid+'_thumbnail_metadata.json');mp.write_bytes(raw)
            info=json.loads(raw)['query']['pages'][str(row['pageid'])]['imageinfo'][0]
            if info['sha1']!=row['imageinfo']['sha1']:raise ValueError('source revision drift')
            image_url=info.get('thumburl')
            if not image_url:raise ValueError('no standard thumbnail returned')
            data=get(image_url);path=out/'images'/(sid+'.jpg');path.write_bytes(data)
            with Image.open(path) as im:
                im.load();w,h=im.size
                if (w,h)!=(info['thumbwidth'],info['thumbheight']):raise ValueError('thumbnail dimensions mismatch')
                if im.format!='JPEG':
                    new=path.with_suffix('.png');path.rename(new);path=new
            digest=sha256(path)
            if digest in seen:raise ValueError('duplicate image bytes')
            seen.add(digest)
            record.update(status='downloaded',path=str(path.resolve()),sha256=digest,width=w,height=h,image_url=image_url,metadata_sha256=sha256(mp),original_sha1=info['sha1'],original_resolution=False)
        except Exception as exc:
            record.update(status='failed',error=type(exc).__name__+': '+str(exc))
            if isinstance(exc,urllib.error.HTTPError) and exc.code==429:stopped=True
        downloads.append(record);write_jsonl(out/'downloads.jsonl',downloads)
        print('DOWNLOAD',row['candidate_rank'],record['status'],sum(r['status']=='downloaded' for r in downloads),flush=True)
        if stopped:break
        time.sleep(2)
    write_json(out/'summary.json',dict(status='stopped_on_rate_limit' if stopped else 'acquisition_finished_annotation_pending',downloaded=sum(r['status']=='downloaded' for r in downloads),failed=sum(r['status']=='failed' for r in downloads),queue_total=len(rows),attempted=len(downloads),accepted=0,evidence_verified=False,config=config))


if __name__=='__main__':main()
