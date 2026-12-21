"""Cache Argoverse 2 metadata for the noncommercial S1 study.

Run with CACHE RUN. Fetch the two labelled log indexes and per-log calibration,
pose, map filenames and cuboids. Resume only verified source downloads. Never
fetch test data, point clouds, or the complete image collection.
"""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import sys
import threading
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZipInfo

import pyarrow.feather as feather
import requests

from v4_s1_history import digest
from v4_s1_packet import dumps, read, save

BASE='https://argoverse.s3.amazonaws.com/'
ROOT='datasets/av2/sensor/'
FILES=('annotations','calibration/egovehicle_SE3_sensor','calibration/intrinsics','city_SE3_egovehicle')
SEED=20261225
THREAD=threading.local()


def get(key='',**params):
    if not hasattr(THREAD,'session'):
        THREAD.session=requests.Session()
    for i in range(4):
        try:
            response=THREAD.session.get(BASE+key,params=params,timeout=(6,22))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if i==3:
                raise
            time.sleep(1+i)


def listing(prefix,folders=False):
    xml=ET.fromstring(get(prefix=prefix,delimiter='/',**{'list-type':2}))
    if xml.findtext('{*}IsTruncated')!='false':
        raise ValueError('incomplete listing')
    query='{*}CommonPrefixes/{*}Prefix' if folders else '{*}Contents/{*}Key'
    return sorted(e.text for e in xml.findall(query))


def log_path(cache,key):
    return cache/'logs'/(key.rstrip('/').split('/')[-1]+'.zip')


def table(z,name):
    return feather.read_table(io.BytesIO(z.read(name+'.feather')),use_threads=False)


def cache_log(cache,key):
    dest=log_path(cache,key)
    if not dest.exists():
        out=io.BytesIO()
        with ZipFile(out,'w') as z:
            z.writestr(ZipInfo('map.json'),dumps(listing(key+'map/')))
            for name in FILES:
                filename=name+'.feather'
                data=get(key+filename)
                if feather.read_table(io.BytesIO(data),use_threads=False).num_rows==0:
                    raise ValueError(filename)
                z.writestr(ZipInfo(filename),data)
        with dest.open('xb') as f:
            f.write(out.getvalue())
    data=dest.read_bytes()
    with ZipFile(io.BytesIO(data)) as z:
        if z.testzip() or not all(k.startswith(key) for k in json.loads(z.read('map.json'))):
            raise ValueError('damaged archive')
    return dict(key=key,sha256=digest(data))


def fetch(cache,run):
    queue=run/'log_queue.json'
    if not queue.exists():
        keys=listing(ROOT+'train/',True)+listing(ROOT+'val/',True)
        if len(keys)!=len(set(keys)) or len(keys)!=850:
            raise ValueError(len(keys))
        random.Random(SEED).shuffle(keys)
        save(queue,keys)
    keys=read(queue)
    def job(key):
        try:
            return cache_log(cache,key)
        except Exception as exc:
            return dict(key=key,error=str(exc))
    with ThreadPoolExecutor(12) as workers:
        rows=[]
        for i,row in enumerate(workers.map(job,keys),1):
            rows.append(row)
            if 'error' in row or i%50==0:
                print(i,row,flush=True)
    if any('error' in r for r in rows):
        raise ValueError('retry source fetch before analysis')
    save(run/'logs.json',rows)


if __name__=='__main__':
    fetch(*map(Path,sys.argv[1:]))
