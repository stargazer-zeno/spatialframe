"""Acquire a small public candidate inventory, never an accepted evaluation set.

Usage: conda run -n spatialframe python scripts/prepare_query_repair_sources.py --out NEW_DIR
Inputs are nine explicitly discovered Commons file pages, no predictions. Outputs
compact attribution/license/download/dedup records; images stay in the run cache.
SHA256 and dHash only flag possible overlap, never certify source independence.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import socket
import urllib.parse
import urllib.request
from PIL import Image,ImageOps

TITLES=['Tennis Player in Action.jpg','The player.jpg','A man doing Isometric walking.jpg',
        'Fit walking.webmhd.webm','Caroline Vis.jpg','Murray and towel girl.JPG',
        'Ed Richards kicking.4.jpg','Jeremy Cameron kicking.jpg','Warinerbeijing.jpg']

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SpatialframeResearch/0.1 source-inventory'}),timeout=25) as response:
        return response.read()

def dhash(image):
    image=image.convert('L').resize((9,8))
    values=list(image.getdata())
    return sum((values[y*9+x]>values[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))

def build(out):
    out.mkdir(parents=True,exist_ok=False)
    run=Path('artifacts/runs')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+socket.gethostname()+'_source_inventory')
    run.mkdir(parents=True,exist_ok=False)
    records=[]
    for i,title in enumerate(TITLES):
        row=dict(candidate_id=f'W{i+1:02}',title=title,status='candidate_only',human_review=None,evidence_verified=False,accepted=False,
                 source_url='https://commons.wikimedia.org/wiki/File:'+urllib.parse.quote(title.replace(' ','_')),
                 source_video_isolation='unresolved: historical original URLs/video identities incomplete',
                 stratum=None,answerability='unreviewed',geometry='unreviewed',license_status='unverified')
        try:
            url='https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(dict(action='query',format='json',prop='imageinfo',iiprop='url|extmetadata|sha1|size',titles='File:'+title))
            data=json.loads(get(url));page=next(iter(data['query']['pages'].values()));info=page['imageinfo'][0];meta=info['extmetadata']
            row.update(page_id=page['pageid'],license_status='file_page_metadata_retrieved_not_legal_clearance',
                       license={k:meta.get(k,{}).get('value') for k in ('LicenseShortName','LicenseUrl','Artist','Credit','AttributionRequired','UsageTerms','DateTimeOriginal')},
                       download_url=info['url'],remote_sha1=info['sha1'],width=info['width'],height=info['height'])
            if title.endswith('.webm'):
                row.update(download_status='not_downloaded_video_lead',dedup_status='not_run_video');records.append(row);continue
            content=get(info['url']);assert hashlib.sha1(content).hexdigest()==info['sha1']
            path=run/(row['candidate_id']+'.jpg');path.write_bytes(content)
            with Image.open(path) as im:
                row.update(dhash=dhash(im),mirror_dhash=dhash(ImageOps.mirror(im)))
            row.update(local_path=str(path),download_status='downloaded_sha1_verified',sha256=hashlib.sha256(content).hexdigest())
        except Exception as exc:
            row.update(download_status='failed',error=f'{type(exc).__name__}: {exc}')
        records.append(row)
    history=[];errors=[]
    for path in sorted(Path('data/mirrorqa_dedup_v1/images').iterdir()):
        try:
            content=path.read_bytes()
            with Image.open(path) as im:h=dhash(im)
            history.append((str(path),hashlib.sha256(content).hexdigest(),h))
        except Exception as exc:errors.append(dict(path=str(path),error=str(exc)))
    for row in records:
        if 'sha256' not in row:continue
        matches=[]
        for path,sha,h in history:
            distance=min((h^row['dhash']).bit_count(),(h^row['mirror_dhash']).bit_count())
            if sha==row['sha256'] or distance<=6:matches.append(dict(path=path,exact=sha==row['sha256'],dhash_distance=distance))
        row.update(dedup_status='screened_not_certified',historical_overlap_candidates=matches,
                   nearest_dhash_distance=min(min((h^row['dhash']).bit_count(),(h^row['mirror_dhash']).bit_count()) for _,_,h in history))
    result=dict(retrieved_utc=datetime.now(timezone.utc).isoformat(),selection='public searches for tennis/walking/running/kicking, no model outcomes; discovery list is NOT the frozen 80-source sample',
                records=records,accepted_sources=0,accepted_questions=0,shortage_sources=80,
                shortages={k:20 for k in ('upper_same','upper_opposite','lower_same','lower_opposite')},
                historical_images_screened=len(history),historical_read_errors=errors,dedup_rule='SHA256 equality + original/mirrored 64-bit horizontal dHash distance <=6 flags; crop/series/source/video review remains required',
                cache=str(run),storage='compact inventory Git; source originals downloadable by URL and SHA1, local cache ignored; no transfer-required model weights')
    (out/'inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('accepted_sources','shortage_sources','historical_images_screened','cache')}))
    for row in records:print(row['candidate_id'],row['download_status'],row.get('license',{}).get('LicenseShortName'),len(row.get('historical_overlap_candidates',[])))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    build(p.parse_args().out)
