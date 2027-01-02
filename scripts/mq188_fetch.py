"""Fetch only missing ranges, verify each receipt, and stream the public archive digest.

python3 -BI scripts/mq188_fetch.py PARTS PREVIOUS_VIDEO NEW_ARCHIVE_JSON
One process owns this cache. The downloader writes immutable, disjoint 8 MiB blocks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from hashlib import sha256, md5
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

URL = "https://archive.org/download/aspset510/aspset510_v1_trainval-videos.tar.gz"
TOTAL = 23719067106
OFFICIAL = "917a7b4724d7fb8e1db80783466e339d"
BLOCK = 8*2**20
PREVIOUS = "5c65cf79f071fa600317f92625b16aa22d84b4732664e4219ddc7a1a9d18d1d3"
COUNT = (TOTAL+BLOCK-1)//BLOCK


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def publish(path,b):
    """Commit a closed file without overwriting an existing result."""
    tmp = path.with_name("."+path.name+"."+uuid4().hex+".temp")
    with tmp.open("xb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,path)
    tmp.unlink()


def write(path,record):
    publish(path,(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())


def part(folder,i):
    check(0<=i<COUNT,"offset")
    p = folder/f"{i*BLOCK:012d}.part"
    m = p.with_suffix(".json")
    check(not p.is_symlink() and not m.is_symlink(),"link")
    return p,m


def details(i,data):
    start = i*BLOCK
    end = min(start+BLOCK,TOTAL)-1
    check(len(data)==end-start+1,"wrong block size")
    return dict(start=start,end=end,total=TOTAL,url=URL,sha256=sha256(data).hexdigest())


def verified(folder,i):
    p,m = part(folder,i)
    row = json.loads(m.read_bytes())
    data = p.read_bytes()
    check(row==details(i,data),f"corrupt block {i}")
    return data,row


def missing(folder):
    pending = []
    for i in range(COUNT):
        p,m = part(folder,i)
        if not m.exists():
            pending.append(i)
        else:
            verified(folder,i)
    return pending


def batches(indices,width=4):
    group = []
    for i in indices:
        if group and (len(group)==width or i!=group[-1]+1):
            yield group
            group = []
        group.append(i)
    if group:
        yield group


def response(data,headers,start,end):
    rows = headers.decode(errors="replace").lower().splitlines()
    codes = [r.split()[1] for r in rows if r.startswith("http/")]
    ranges = [r.strip() for r in rows if r.startswith("content-range:")]
    if codes and codes[-1]=="429":
        delay = next((r.split(":",1)[1].strip() for r in reversed(rows)
                      if r.startswith("retry-after:")),"60")
        time.sleep(max(60,int(delay) if delay.isdigit() else 60))
    check(codes and codes[-1]=="206" and len(data)==end-start+1 and ranges and
          ranges[-1]==f"content-range: bytes {start}-{end}/{TOTAL}","invalid range "+str(codes))
    return data


def request(group):
    start,end = group[0]*BLOCK,min(TOTAL,(group[-1]+1)*BLOCK)-1
    args = ["curl","-fsSL","--proto","=https","--max-redirs","4","--max-time","140",
            "--connect-timeout","15","--max-filesize",str(end-start+1),"--range",
            f"{start}-{end}","--dump-header","/dev/stderr",URL]
    r = subprocess.run(args,capture_output=True)
    try:
        data = response(r.stdout,r.stderr,start,end)
    except ValueError as e:
        raise ValueError(f"{e} exit {r.returncode} bytes {len(r.stdout)}") from e
    check(r.returncode==0,"curl exit "+str(r.returncode))
    return data


def fetch(folder,group):
    data = request(group)
    for j,i in enumerate(group):
        value = data[j*BLOCK:(j+1)*BLOCK]
        p,m = part(folder,i)
        row = details(i,value)
        if not p.exists():
            publish(p,value)
        check(p.read_bytes()==value,f"orphan mismatch {i}")
        if not m.exists():
            write(m,row)
        check(json.loads(m.read_bytes())==row,"receipt")
    return len(data)


def acquire(folder,indices):
    queue = [(g,0) for g in reversed(list(batches(indices)))]
    active,failed = {},[]
    t = time.monotonic()
    done = COUNT-len(indices)
    with ThreadPoolExecutor(max_workers=4) as pool:
        while active or queue:
            while queue and len(active)<4:
                g,k = queue.pop()
                active[pool.submit(fetch,folder,g)] = g,k
            for future in wait(active,return_when=FIRST_COMPLETED).done:
                g,k = active.pop(future)
                try:
                    n = future.result()
                except ValueError as exc:
                    print("failure",g,k,str(exc),flush=True)
                    if k>=4:
                        failed.extend(g)
                    else:
                        queue.extend((h,k+1) for h in reversed(list(batches(g,max(1,len(g)//2)))))
                    continue
                done += len(g)
                print("received",g[0],g[-1],n,"blocks",done,"of",COUNT,
                      "seconds",round(time.monotonic()-t,2),flush=True)
    check(not failed,"retry missing ranges "+str(failed))


def main(folder,previous,out):
    check(folder.is_dir() and not folder.is_symlink() and not out.exists(),"paths")
    b = previous.read_bytes()
    check(sha256(b).hexdigest()==PREVIOUS,"previous receipt")
    meta = json.loads(b)
    first = meta["blocks"]+meta["extra"]
    check(len(first)==91,"prefix size")
    for i,row in enumerate(first):
        check(verified(folder,i)[1]==row,"prefix changed")
    print("verified prior",len(first),"next offset",len(first)*BLOCK,flush=True)
    todo = missing(folder)
    print("missing",len(todo),"of",COUNT,flush=True)
    acquire(folder,todo)
    manifest = []
    official = md5(usedforsecurity=False)
    full = sha256()
    for i in range(COUNT):
        data,row = verified(folder,i)
        manifest.append(row)
        official.update(data)
        full.update(data)
        if i%100==0:
            print("stream verify",i,flush=True)
    check(official.hexdigest()==OFFICIAL,"author checksum mismatch")
    write(out,dict(source=URL,total=TOTAL,sha256=full.hexdigest(),official_md5=OFFICIAL,
                   blocks=manifest,code=sha256(Path(__file__).read_bytes()).hexdigest(),
                   previous=PREVIOUS))
    print("verified archive",TOTAL,full.hexdigest(),sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","previous","out"):
        cli.add_argument(name,type=Path)
    main(**vars(cli.parse_args()))
