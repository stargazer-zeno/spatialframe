"""Plan paired views from released poses, then seal frames separately from identities.

Use python scripts/mq9_views.py plan|choose|fixed|prepare DATA RUN with NumPy, OpenCV and SciPy.
The RGB images and annotations are private research inputs. See mq9_fetch.py.
"""
import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import tarfile
import numpy as np
from mq8_data import digest, dump
from mq9_fetch import SESSIONS, INDEX

LIMIT_US = 3000
GAP = 12
CAP = 12


def camera(row):
    from scipy.spatial.transform import Rotation
    _, w, h, fx, fy, cx, cy, *rest = row.split()
    assert (int(w),int(h)) == (1280,720)
    mat = np.array([[float(fx),0,float(cx)],[0,float(fy),float(cy)],[0,0,1]])
    dist = np.array(rest[:4],float)
    rot = Rotation.from_quat(np.array(rest[5:9],float)[[1,2,3,0]]).as_matrix()
    return rest[4], (mat,dist,rot,np.array(rest[9:],float))


def project(xyz, calib):
    k,(a,b,p,q),rot,t = calib
    cam = xyz @ rot.T + t
    x = cam[...,0]/cam[...,2]
    y = cam[...,1]/cam[...,2]
    r = x*x+y*y
    radial = 1+a*r+b*r*r
    u = x*radial+2*p*x*y+q*(r+2*x*x)
    v = y*radial+p*(r+2*y*y)+2*q*x*y
    uv = np.stack([k[0,0]*u+k[0,2],k[1,1]*v+k[1,2]],axis=-1)
    return uv,cam[...,2]


def select_times(frames, valid, signs):
    # Avoid adjacent-frame duplicates. Keep strata large enough for a derangement.
    groups = []
    for v in (False, True):
        ids = np.flatnonzero(valid & (signs==v))
        keep = []
        for i in ids:
            if not keep or frames[i]-frames[keep[-1]] >= GAP:
                keep.append(int(i))
        groups.append(keep if len(keep)>=2 else [])
    idx = []
    for k,g in enumerate(groups):
        count = min(len(g),CAP-min(CAP//2,len(groups[1-k])))
        idx.extend(g[i] for i in np.linspace(0,len(g)-1,count,dtype=int))
    return sorted(idx)


def candidates(tar, session, seq, available, excluded=None):
    root = f"{session}/keypoints_3d/{seq:03}/"
    hands = []
    palm = [0,5,9,13,17]
    for side in ("left","right"):
        chosen = json.load(tar.extractfile(root+f"chosen_frames_{side}.json"))
        rows = [json.loads(line) for line in tar.extractfile(root+side+".jsonl")]
        if not chosen or chosen[0]<0 or chosen[-1]>=len(rows) or sorted(set(chosen))!=chosen:
            return []
        # Raw JSONL has unchosen rows too. It is indexed by original frame id.
        hands.append({f:rows[f] for f in chosen})
    both = np.array(sorted(hands[0].keys() & hands[1].keys()))
    if len(both)<2:
        return []
    joints = np.array([[h[f] for h in hands] for f in both],float)[:,:,palm]
    assert joints.shape[1:]==(2,5,4)
    xyz = joints[...,:3]
    reliable = (joints[...,3]>=.5).all((1,2)) & np.isfinite(xyz).all((1,2,3))
    spans = np.linalg.norm(xyz[:,:,0]-xyz[:,:,2],axis=-1)
    reliable &= ((spans>.04)&(spans<.15)).all(1)
    cams = dict(camera(l) for l in tar.extractfile(session+"/optim_params.txt").read().decode().splitlines()
                if l.strip() and not l.startswith("#"))
    eligible = {}
    for c in sorted(set(cams) & set(available)):
        with np.errstate(invalid="ignore",divide="ignore"):
            uv,z = project(xyz,cams[c])
        xy = uv.mean(2)
        gap = xy[:,0,0]-xy[:,1,0]
        ok = (reliable & (z>.2).all((1,2)) & (uv>[32,32]).all((1,2,3)) &
              (uv<[1248,688]).all((1,2,3)) & (np.abs(gap)>=80))
        # Favor a resolved palm and avoid severe foreshortening.
        span = np.linalg.norm(uv[:,:,0]-uv[:,:,2],axis=-1)
        ok &= (span>=35).all(1)
        if ok.sum()>=2:
            eligible[c] = (ok,gap>0,xy)
    options = []
    if excluded is not None:
        keep = ~np.isin(both,list(excluded))
        for c,(ok,sign,xy) in eligible.items():
            if available[c][0]>14000000:
                continue
            idx = select_times(both,ok & keep,sign)
            n = int(sign[idx].sum())
            k = min(n,len(idx)-n)
            if k<2:
                continue
            use = []
            for v in [False,True]:
                choices = [i for i in idx if sign[i]==v]
                use.extend(choices[i] for i in np.linspace(0,len(choices)-1,k,dtype=int))
            h = float((-cams[c][3]@cams[c][2])[2])
            frames = [dict(frame=int(both[i]),points=[xy[i].tolist()]) for i in sorted(use)]
            options.append(dict(session=session,seq=seq,cams=[c],score=(k,h),
                                frames=frames,bytes=available[c][0],common=int(len(both))))
        return options
    for a,b in itertools.combinations(eligible,2):
        if abs(available[a][1]-available[b][1])>2400 or available[a][0]+available[b][0]>14000000:
            continue
        oa,sa,pa = eligible[a]
        ob,sb,pb = eligible[b]
        indices = select_times(both,oa & ob & (sa!=sb),sa)
        if len(indices)<4:
            continue
        count = int(sa[indices].sum())
        mixed = min(count,len(indices)-count)
        margin = min(float(np.median(abs(p[indices,0,0]-p[indices,1,0]))) for p in (pa,pb))
        heights = [float((-cams[c][3]@cams[c][2])[2]) for c in (a,b)]
        score = (len(indices)+2*mixed, mixed, min(heights), margin)
        options.append((score,a,b,indices))
    if not options:
        return []
    results = []
    for score,a,b,indices in sorted(options,reverse=True)[:5]:
        frames = []
        for i in indices:
            frames.append(dict(frame=int(both[i]),points=[eligible[c][2][i].tolist() for c in (a,b)]))
        results.append(dict(session=session,seq=seq,cams=[a,b],score=score,frames=frames,
                            bytes=available[a][0]+available[b][0],common=int(len(both))))
    return results


def plan(data,run, fixed=False):
    excluded = defaultdict(set)
    if fixed:
        from mq8_data import checked
        for r in checked(run.parent/"pilot","sides.jsonl","labels.seal.json"):
            excluded[r["session"],r["seq"]].add(r["frame"])
    assert digest(data/"index.csv.gz")==INDEX
    avail = {s:defaultdict(dict) for s in SESSIONS}
    with gzip.open(data/"index.csv.gz","rt") as f:
        for row in csv.DictReader(f):
            s = row['session']
            if s in avail and row['file'].endswith(".mp4"):
                avail[s][int(row["sequence"])][row["camera"]]=(
                    int(row["size"]),int(Path(row["file"]).stem.rsplit("_",1)[1]))
    selected = []
    for s in SESSIONS:
        options = []
        with tarfile.open(data/(s+".tar.gz")) as t:
            names = set(t.getnames())
            for n,cams in sorted(avail[s].items())[:5]:
                if all(f"{s}/keypoints_3d/{n:03}/{side}.jsonl" in names for side in ("left","right")):
                    options += candidates(t,s,n,cams,excluded[s,n] if fixed else None)
        if fixed:
            if options:
                selected.append(max(options,key=lambda o:o["score"]))
            continue
        best = {}
        for entry in options:
            best.setdefault(entry["seq"],entry)
        chosen = sorted(best.values(),key=lambda p:p["score"],reverse=True)[:2]
        print(s, [(p["seq"],len(p["frames"]),p["score"][1],round(p["score"][2],2),
                  p["bytes"]) for p in chosen],flush=True)
        selected += [o for c in chosen for o in options if o["seq"]==c["seq"]]
    print("candidates",sum(len(p["frames"]) for p in selected),
          "bytes",sum(p["bytes"] for p in selected))
    dump(run/("pairs.json" if fixed else "candidates.json"),selected)


def timestamps(path):
    result = []
    for i,line in enumerate(path.read_text().splitlines()):
        prefix,t,j = line.split("_")
        assert prefix=="frame" and int(j)==i and (not result or int(t)>result[-1])
        result.append(int(t))
    return result


def timed(data,block):
    s,n = block["session"],block["seq"]
    tables = [timestamps(data/f"{s}_{n:03}_{cam}.txt") for cam in block["cams"]]
    strata = [0,0]
    for item in block["frames"]:
        f = item["frame"]
        assert f < min(map(len,tables))-5
        if abs(tables[0][f]-tables[1][f])<=LIMIT_US:
            a,b = item["points"][0]
            strata[int(a[0]>b[0])] += 1
    keep = [n if n>=2 else 0 for n in strata]
    return sum(keep)+2*min(keep), min(keep), block["score"]


def choose(data,run):
    seqs = defaultdict(list)
    for block in json.loads((run/"candidates.json").read_bytes()):
        seqs[block["session"],block["seq"]].append(block)
    keep = []
    for key,blocks in seqs.items():
        best = max(blocks,key=lambda b:timed(data,b))
        sc,m,_ = timed(data,best)
        print(*key,sc-2*m,m,flush=True)
        if sc:
            keep.append(best)
    dump(run/"pairs.json",keep)


def prepare(data,run):
    import cv2
    frames = data/"frames"
    frames.mkdir(exist_ok=True)
    annotations,public,regions,stats = [],[],[],[]
    sources = {}
    for block in json.loads((run/"pairs.json").read_bytes()):
        s,n = block["session"],block["seq"]
        prefix = [f"{s}_{n:03}_{c}" for c in block["cams"]]
        times = [timestamps(data/(name+".txt")) for name in prefix]
        views = len(prefix)
        assert views in (1,2)
        groups = defaultdict(list)
        lags = []
        for item in block["frames"]:
            f = item["frame"]
            assert f<min(map(len,times))-5
            dt = abs(times[0][f]-times[-1][f])
            lags.append(dt)
            if dt<=LIMIT_US:
                a,b = item["points"][0]
                groups[int(a[0]>b[0])].append((f,item["points"],dt))
        use = {f:(xy,dt) for g in groups.values() if len(g)>1 for f,xy,dt in g}
        stats.append(dict(session=s,seq=n,lags=lags,used=len(use)))
        print(s,n,len(lags),max(lags),len(use),flush=True)
        ids = {}
        for k,name in enumerate(prefix):
            for ext in (".mp4",".txt"):
                sources[name+ext]=digest(data/(name+ext))
            video = cv2.VideoCapture(str(data/(name+".mp4")))
            assert video.isOpened()
            for f in range(max(use,default=-1)+1):
                ok,im = video.read()
                assert ok and im.shape==(720,1280,3)
                if f in use:
                    key = hashlib.sha256(f"{name}/{f}".encode()).hexdigest()[:24]
                    path = frames/(key+".png")
                    buf = cv2.imencode(".png",im)[1].tobytes()
                    if not path.exists():
                        with path.open("xb") as fp:
                            fp.write(buf)
                    assert path.read_bytes()==buf
                    ids[f,k] = dict(id=key,image=str(path.resolve()),sha=digest(path))
            video.release()
        for f,(xy,dt) in sorted(use.items()):
            for k in range(views):
                item = ids[f,k]
                public.append(item)
                regions.append(dict(id=item["id"],points=sorted(xy[k])))
                annotations.append(dict(id=item["id"],session=s,seq=n,frame=f,lag_us=dt,
                                        camera=block["cams"][k],left=int(xy[k][0][0]>xy[k][1][0])))
            if views==2:
                assert annotations[-1]["left"]!=annotations[-2]["left"]
    assert len({r["sha"] for r in public})==len(public)>0
    for name,rows,seal in [("public",public,"inputs"),("regions",regions,"pose"),
                           ("sides",annotations,"labels")]:
        file = name+".jsonl"
        with (run/file).open("x") as fp:
            for r in rows:
                print(json.dumps(r,allow_nan=False),file=fp)
        dump(run/(seal+".seal.json"),dict(n=len(rows),source=digest(run/"pairs.json"),
             code=digest(Path(__file__)),files={file:digest(run/file)}))
    dump(run/"timing.json",dict(opencv=cv2.__version__,sources=sources,stats=stats))
    print("prepared",len(public),"images")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["plan","choose","fixed","prepare"])
    p.add_argument("data",type=Path)
    p.add_argument("run",type=Path)
    a = p.parse_args()
    if a.command=="fixed":
        plan(a.data,a.run,fixed=True)
    else:
        {"plan":plan,"choose":choose,"prepare":prepare}[a.command](a.data,a.run)
