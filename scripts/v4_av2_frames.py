"""Fetch the nearest timestamped photograph and interpolate AV2 cuboids.

Run with CACHE RUN COCO_PILOT_RUN after project. Produces a strict log index
using city, time, position, historical SHA and mirrored dHash checks.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from v4_av2_project import XYZ, QUAT, vec, rot, CORNERS
from v4_av2_sources import log_path, listing, get, table
from v4_s1_history import describe, digest
from v4_s1_packet import read, save
from v4_s1_verify import filehash, require

DEV_CITIES=('WDC','DTW')


def lines(p):
    return list(map(json.loads,p.read_text().splitlines()))


def nearby(a,b):
    x,y=a['candidate'],b['candidate']
    return a['city']==b['city'] and (abs(x['stamp']-y['stamp'])<25_000_000_000 or
        np.linalg.norm(np.array(x['city_xy'])-y['city_xy'])<30)


def interpolate(t,v,stamp):
    # Interpolate in the moving ego frame between adjacent lidar sweeps.
    diff=stamp-v['timestamp_ns']
    if not diff:
        return v
    times=t['timestamp_ns'].to_numpy()
    track=t['track_uuid'].to_numpy()
    ids=np.flatnonzero((track==v['track_uuid'])&((times>v['timestamp_ns']) if diff>0 else (times<v['timestamp_ns'])))
    if not len(ids):
        return None
    j=int(ids[np.argmin(abs(times[ids]-stamp))])
    other=t.slice(j,1).to_pylist()[0]
    span=other['timestamp_ns']-v['timestamp_ns']
    if abs(span)>130_000_000 or abs(span)<abs(diff):
        return None
    weight=diff/span
    q0,q1=vec(v,QUAT),vec(other,QUAT)
    if q0@q1<0:
        q1=-q1
    q=q0+weight*(q1-q0)
    p=vec(v,XYZ)+weight*(vec(other,XYZ)-vec(v,XYZ))
    return {**v,**dict(zip(XYZ,p.tolist())),**dict(zip(QUAT,(q/np.linalg.norm(q)).tolist())), 'timestamp_ns':stamp}


def aligned(z,c,stamp):
    t=table(z,'annotations')
    entries=[interpolate(t,v,stamp) for v in c['vehicles']]
    if not all(entries):
        return None
    def cal(name):
        return next(x for x in table(z,'calibration/'+name).to_pylist() if x['sensor_name']==c['camera'])
    e,k=cal('egovehicle_SE3_sensor'),cal('intrinsics')
    origin=vec(e,XYZ)
    m=rot(vec(e,QUAT))
    pos=np.array([vec(v,XYZ) for v in entries])
    size=np.array([vec(v,('length_m','width_m','height_m')) for v in entries])
    turns=rot([vec(v,QUAT) for v in entries])
    cloud=(size[:,None,:]*CORNERS)@turns.swapaxes(-2,-1)+pos[:,None,:]
    def proj(p):
        x=(p-origin)@m
        return x[...,:2]/x[...,2:]*vec(k,('fx_px','fy_px'))+vec(k,('cx_px','cy_px'))
    uv=proj(pos)
    corners=proj(cloud)
    boxes=np.column_stack((corners.min(axis=1),corners.max(axis=1)))
    side=(pos[1:]-pos[0])@turns[0,:,1]
    if (np.any(corners<1) or np.any(corners>=np.array(c['size'])-1) or
        np.min(np.diff(sorted(uv[:,0])))<.045*c['size'][0] or abs(side).min()<1.75 or
        abs(uv-c['uv']).max()>35):
        return None
    return dict(timestamp=stamp,vehicles=entries,uv=uv.tolist(),boxes=boxes.tolist(),lateral=side.tolist(),
                camera_xyz=((pos-origin)@m).tolist(),camera_forward=(turns[0,:,0]@m).tolist())


def photo(cache,row):
    key=row['key']
    c=row['candidate']
    folder=key+'sensors/cameras/'+c['camera']+'/'
    sidecar=cache/'photos'/(Path(key).name+'.json')
    if sidecar.exists():
        listing_row=read(sidecar)
        require(listing_row['source']==digest(json.dumps(c,sort_keys=True).encode()),'changed proposal')
        path=listing_row['path']
    else:
        paths=[p for p in listing(folder) if p.endswith('.jpg')]
        if not paths:
            return dict(reject='no_frames')
        path=min(paths,key=lambda p:abs(int(Path(p).stem)-c['stamp']))
        save(sidecar,dict(source=digest(json.dumps(c,sort_keys=True).encode()),path=path))
    require(path.startswith(folder),'wrong camera')
    stamp=int(Path(path).stem)
    if abs(stamp-c['stamp'])>26_000_000:
        return dict(reject='clock_gap')
    with ZipFile(log_path(cache,key)) as z:
        geometry=aligned(z,c,stamp)
    if not geometry:
        return dict(reject='alignment')
    f=cache/'photos'/(Path(key).name+'.jpg')
    data=f.read_bytes() if f.exists() else get(path)
    with Image.open(io.BytesIO(data)) as im:
        require(list(im.size)==c['size'] and im.format=='JPEG','image mismatch')
    sha=digest(data)
    dh=describe(data,sha)
    if not f.exists():
        with f.open('xb') as out:
            out.write(data)
    return dict(sha=sha,dh=dh,path=path,aligned=geometry)


def screen(rows,history,coco):
    exact=set(history['hashes'])|set(history['legacy_sha'])|{r['sha'] for r in coco}
    hashes=np.array(list(history['hashes'].values())+[r['dh'] for r in coco],dtype=np.uint64).ravel()
    past=[]
    counts=Counter()
    selected={'dev':[],'reserved':[]}
    for r in rows:
        if 'reject' in r:
            counts[r['reject']]+=1
        elif r['sha'] in exact or any(np.bitwise_count(hashes^np.uint64(h)).min()<=8 for h in r['dh']):
            counts['history']+=1
        elif any((h^g).bit_count()<=8 for h in r['dh'] for g in past):
            counts['cohort']+=1
        else:
            past.extend(r['dh'])
            selected['dev' if r['city'] in DEV_CITIES else 'reserved'].append(r['key'])
    return selected,dict(counts)


def run_frames(cache,run,co):
    scan=lines(run/'scan.jsonl')
    require([r['key'] for r in scan]==read(run/'log_queue.json'),'incomplete scan')
    chosen=[]
    for row in scan:
        if row['candidate'] and not any(nearby(row,other) for other in chosen):
            chosen.append(row)
    print('viable',sum(bool(r['candidate']) for r in scan),'spaced',len(chosen),Counter(r['city'] for r in chosen),flush=True)
    with ThreadPoolExecutor(10) as pool:
        frames=[]
        for i,(r,f) in enumerate(zip(chosen,pool.map(lambda r:photo(cache,r),chosen)),1):
            frames.append({**r,**f})
            if i%50==0:
                print(i,flush=True)
    for p in ['history.json','inventory.jsonl']:
        require(filehash(co/p)==read(co/'cohort/manifest.json')['inputs'][p],'history mismatch')
    selected,counts=screen(frames,read(co/'history.json'),lines(co/'inventory.jsonl'))
    print(counts,{k:len(v) for k,v in selected.items()})
    save(run/'frames.json',frames)
    save(run/'pool.json',dict(selected=selected,rejected=counts,spaced=len(chosen),
        viable=sum(bool(r['candidate']) for r in scan),total=len(scan)))


if __name__=='__main__':
    run_frames(*map(Path,sys.argv[1:]))
