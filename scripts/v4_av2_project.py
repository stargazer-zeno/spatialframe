"""Select one three-vehicle view per AV2 log from calibration and cuboids.

Usage: CACHE RUN. Output geometry-only candidates before model use, including
camera, lidar times, occlusion proxies and metric location. No QA scoring.
"""
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from v4_av2_sources import log_path, table
from v4_s1_history import digest
from v4_s1_packet import dumps, read, save

XYZ=('tx_m','ty_m','tz_m')
QUAT=('qw','qx','qy','qz')
CORNERS=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])


def vec(row,fields):
    return np.array([row[k] for k in fields])


def rot(q):
    a=np.asarray(q,dtype=float)
    if not np.allclose(np.linalg.norm(a,axis=-1),1,atol=.001):
        raise ValueError('bad quaternion')
    w,x,y,z=np.moveaxis(a/np.linalg.norm(a,axis=-1,keepdims=True),-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                     2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                     2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1).reshape(a.shape[:-1]+(3,3))


def array(t,cols):
    return np.stack([t[k].to_numpy() for k in cols],axis=-1)


def eligible_triple(box,uv,depth,points,xyz,left,groups,w,prefer_overlap):
    # Foreground AABB coverage approximates occlusion, not a visible-mask label.
    low=box[:,:2]
    high=box[:,2:]
    extent=high-low
    area=np.prod(extent,axis=1)
    inter=np.maximum(0,np.minimum(high[:,None],high)-np.maximum(low[:,None],low))
    nearer=depth[:,None]>depth
    occ=(np.prod(inter,axis=-1)*nearer/area[:,None]).max(axis=1)
    covered=(((uv[:,None]>=low)&(uv[:,None]<=high)).all(axis=-1)&nearer).any(axis=1)
    usable=(points>=12)&(occ<=.42)&~covered&(extent[:,1]>=70)&(extent[:,0]>=85)
    if usable.sum()<3:
        return None
    dx=xyz[None]-xyz[:,None]
    side=(dx*left[:,None]).sum(axis=-1)
    offset=np.abs(uv[:,None,0]-uv[:,0])
    separate=(offset>=w*.05)&(np.abs(side)>=2)&(np.abs(side)>=.24*np.linalg.norm(dx,axis=2))
    quality=np.minimum(extent[:,1],250)+np.minimum(points,120)*.3
    if prefer_overlap:
        quality+=((occ>=.10)&(occ<=.40))*100
    best=None
    for i in np.flatnonzero(usable):
        good=np.flatnonzero(usable&separate[i])
        for k,j in enumerate(good):
            for t in good[k+1:]:
                if offset[j,t]<w*.05:
                    continue
                ix=[i,j,t]
                score=float(quality[ix].sum())
                if best is None or score>best[0]:
                    best=(score,groups[ix].tolist(),uv[ix].tolist(),box[ix].tolist(),occ[ix].tolist())
    return best


def choose(t,intr,ext,prefer):
    stamps=t['timestamp_ns'].to_numpy()
    take=np.unique(stamps)[2:-2:5]
    idx=np.flatnonzero((t['category'].to_numpy()=='REGULAR_VEHICLE') &
                       np.isin(stamps,take)&(t['num_interior_pts'].to_numpy()>=1))
    if len(idx)<3:
        return None
    t=t.take(idx)
    ts=stamps[idx]
    xyz=array(t,XYZ)
    size=array(t,('length_m','width_m','height_m'))
    R=rot(array(t,QUAT))
    corners=(size[:,None,:]*CORNERS)@R.swapaxes(-2,-1)+xyz[:,None,:]
    count=t['num_interior_pts'].to_numpy()
    best=None
    for cam,cal in sorted(intr.items()):
        if not cam.startswith('ring_'):
            continue
        w,h=cal['width_px'],cal['height_px']
        c=ext[cam]
        # AV2 calibration is ego_SE3_sensor; row vectors use the inverse rotation here.
        M=rot(vec(c,QUAT))
        origin=vec(c,XYZ)
        a=(corners-origin)@M
        ids=np.flatnonzero((a[:,:,2].min(axis=1)>1)&(a[:,:,2].mean(axis=1)<40))
        if len(ids)<3:
            continue
        def project(x):
            return x[...,:2]/x[...,2:]*vec(cal,('fx_px','fy_px'))+vec(cal,('cx_px','cy_px'))
        uv=project(a[ids])
        lo=uv.min(axis=1)
        hi=uv.max(axis=1)
        valid=(lo>10).all(axis=1)&(hi<[w-10,h-10]).all(axis=1)
        box=np.column_stack([lo,hi])[valid]
        ids=ids[valid]
        centers=(xyz[ids]-origin)@M
        pix=project(centers)
        times,counts=np.unique(ts[ids],return_counts=True)
        for stamp in times[counts>=3]:
            loc=np.flatnonzero(ts[ids]==stamp)
            g=ids[loc]
            choice=eligible_triple(box[loc],pix[loc],centers[loc,2],count[g],xyz[g],R[g,:,1],g,w,prefer)
            if choice is None or (best and best['score']>=choice[0]):
                continue
            score,ix,uvs,boxes,overlap=choice
            best=dict(score=score,camera=cam,stamp=int(stamp),size=[w,h],uv=uvs,box=boxes,
                      overlap=overlap,vehicles=t.take(ix).to_pylist())
    return best


def process(task):
    cache,entry=task
    key=entry['key']
    raw=log_path(cache,key).read_bytes()
    if digest(raw)!=entry['sha256']:
        raise ValueError('log changed')
    with ZipFile(io.BytesIO(raw)) as z:
        city=re.search(r'____([A-Z]{3})_city_',z.read('map.json').decode()).group(1)
        def calibration(name):
            return {r['sensor_name']:r for r in table(z,'calibration/'+name).to_pylist()}
        prefer=int(digest(key.encode())[-1],16)%2==0
        result=choose(table(z,'annotations'),calibration('intrinsics'),
                      calibration('egovehicle_SE3_sensor'),prefer)
        if result:
            poses=table(z,'city_SE3_egovehicle')
            j=int(np.argmin(abs(poses['timestamp_ns'].to_numpy()-result['stamp'])))
            loc=poses.slice(j,1).to_pylist()[0]
            result['city_xy']=vec(loc,XYZ)[:2].tolist()
    return dict(key=key,city=city,prefer_overlap=prefer,candidate=result)


def scan(cache,run):
    entries=read(run/'logs.json')
    if [e['key'] for e in entries]!=read(run/'log_queue.json'):
        raise ValueError('changed log order')
    with ProcessPoolExecutor(4) as pool,(run/'scan.jsonl').open('x') as f:
        for i,row in enumerate(pool.map(process,[(cache,e) for e in entries]),1):
            print(dumps(row),file=f,flush=True)
            if i%100==0:
                print('scanned',i,flush=True)


if __name__=='__main__':
    scan(*map(Path,sys.argv[1:]))
