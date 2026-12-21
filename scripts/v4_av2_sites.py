"""Check AV2 log provenance, track reuse and geographic dependence.

Run CACHE RUN. Recheck selected raw metadata and trajectory intervals against
sealed digests. Save spatial components and summary without reading answer files.
"""
from collections import Counter
from itertools import combinations
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from v4_av2_project import XYZ, array
from v4_av2_sources import log_path, table
from v4_s1_history import digest
from v4_s1_packet import read,save
from v4_s1_verify import require,filehash


def components(rows,radius,join_times=False):
    parents={k:k for k in rows}
    def root(a):
        while parents[a]!=a:
            a=parents[a]
        return a
    for a,b in combinations(sorted(rows),2):
        x,y=rows[a],rows[b]
        overlap=join_times and max(x['first'],y['first'])<=min(x['last'],y['last'])
        if x['city']==y['city'] and (np.linalg.norm(np.subtract(x['xy'],y['xy']))<radius or overlap):
            parents[root(b)]=root(a)
    return {k:root(k) for k in rows}


def collect(cache,run):
    folder=run/'cohort'
    seal=read(folder/'manifest.json')
    for name in ['logs.json','frames.json']:
        require(filehash(run/name)==seal['inputs'][name],'source changed')
    pins={e['key']:e['sha256'] for e in read(run/'logs.json')}
    frames={r['key']:r for r in read(run/'frames.json')}
    rows={}
    all_tracks=set()
    shared_tracks=set()
    targets=[]
    for split in ['dev','reserved']:
        name=split+'.sources.json'
        require(filehash(folder/name)==seal['files'][name],'split changed')
        for sha,record in read(folder/name).items():
            key=record['key']
            f=frames[key]
            data=log_path(cache,key).read_bytes()
            require(digest(data)==pins[key],'metadata mismatch')
            with ZipFile(io.BytesIO(data)) as z:
                pose=table(z,'city_SE3_egovehicle')
                times=pose['timestamp_ns'].to_numpy()
                xy=array(pose,XYZ)[:,:2]
                candidates={v['track_uuid'] for v in f['aligned']['vehicles']}
                tracks=set(table(z,'annotations')['track_uuid'].to_pylist())
                require(len(candidates)==3 and candidates<=tracks,'target identity mismatch')
                shared_tracks.update(tracks & all_tracks)
                all_tracks.update(tracks)
                targets.extend(candidates)
                j=int(np.argmin(abs(times-f['aligned']['timestamp'])))
                require(abs(int(times[j])-f['aligned']['timestamp'])<=10_000_000,'missing pose')
                rows[sha]=dict(city=f['city'],split=split,xy=xy[j].tolist(),first=int(times.min()),
                               last=int(times.max()),t=f['aligned']['timestamp'],camera=f['candidate']['camera'])
    require(len(set(targets))==len(targets)==1080,'reused subject')
    distances=[]
    gaps=[]
    overlaps=[]
    for a,b in combinations(rows.values(),2):
        if a['city']!=b['city']:
            continue
        require(a['split']==b['split'],'cross-city leakage')
        distances.append(float(np.linalg.norm(np.subtract(a['xy'],b['xy']))))
        gaps.append(abs(a['t']-b['t'])*1e-9)
        start=max(a['first'],b['first'])
        end=min(a['last'],b['last'])
        if start<=end:
            overlaps.append(dict(split=a['split'],city=a['city'],distance_m=distances[-1],
                                 overlap_seconds=(end-start)*1e-9))
    memberships={}
    sizes={}
    for split in ['dev','reserved']:
        sub={k:r for k,r in rows.items() if r['split']==split}
        m=components(sub,100)
        conservative=components(sub,100,join_times=True)
        memberships[split]=conservative
        counts=Counter(m.values())
        sizes[split]=dict(images=len(m),sites=len(counts),largest=max(counts.values()),
                          joint_components=len(set(conservative.values())),
                          cameras=dict(Counter(r['camera'] for r in sub.values())))
    summary=dict(min_distance_m=min(distances),min_time_s=min(gaps),same_city_interval_overlap=overlaps,
                 unique_marked_tracks=len(set(targets)),all_tracks=len(all_tracks),
                 shared_log_tracks=len(shared_tracks),components_100m=sizes)
    save(run/'site_clusters.json',dict(memberships=memberships,summary=summary))
    print(summary)


if __name__=='__main__':
    collect(*map(Path,sys.argv[1:]))
