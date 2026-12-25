"""Prepare MQ15 DSR-Train prompts, timed frames and separate answers.

    python -B scripts/mq15_video.py DATA NEW_PLAN --split dev
    python -B scripts/mq15_video.py DATA NEW_PLAN --split hold --frozen DEV_PLAN

DATA is motion-suite-20261030. Dev locks both source pools without extracting
hold frames or materializing their answers. Hold may use only this frozen pool.
No annotation or file-name field enters a prompt. Requires PyArrow, PyAV, PIL.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import math
from pathlib import Path
import re
import time

SEED = 20261226
TRAIN = "e001476b45c345af2e974d3aff3f8c80913c3b92c3336e335874f4b051b9ad34"
TYPES = ("rel_dir", "abs_dir")
SIZE = {"dev": 32, "hold": 96}
RESERVE = 16
BOX = re.compile(r"initial bounding box coordinates \[(\d+),(\d+),(\d+),(\d+)\]")
QUESTION = re.compile(
    r"Between ([\d.]+)s and ([\d.]+)s, (?:following the perspective of camera|"
    r"from the perspective of camera at ([\d.]+)s), how does the direction of .+ to .+ change\?")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def token(*fields):
    return sha256(json.dumps([SEED, *fields], separators=(",", ":")).encode()).hexdigest()


def write(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2), file=f)


def read(path):
    return json.loads(path.read_bytes())


def candidate(i, row):
    """Selection has no dependency on video answers or answer frequencies."""
    typ, q, vid = row["type"], row["question"], row["videoID"]
    match = QUESTION.fullmatch(q)
    require(typ in TYPES and match and q.count("bounding box") == 2, "question")
    a, b, stamp = match.groups()
    start, end = float(a), float(b)
    ref = None if stamp is None else float(stamp)
    require((ref is None) == (typ == "rel_dir") and 0 <= start < end, "time_format")
    require(ref is None or start <= ref <= end, "reference_outside")
    boxes = BOX.findall(q)
    require(len(boxes) == 2, "box_format")
    for box in boxes:
        x, y, r, d = map(int, box)
        require(x < r <= 640 and y < d <= 360, "invalid_box")
    raw = row["options"]
    require(len(raw) == 4 and all(s.startswith(k + ". ") for s,k in zip(raw,"ABCD")), "letters")
    opts = [s[3:] for s in raw]
    require(all(s.strip() for s in opts) and len(set(opts)) == 4, "options")
    source, _, segment = vid.rpartition("_")
    require(source and segment.isdigit(), "source")
    return dict(id=i, type=typ, source=source, source_hash=token(source), videoID=vid,
                fingerprint=token(vid, q, opts), start=start, end=end, ref=ref)


def sampled_times(start, end, ref):
    """32 evenly spaced times, pinning one interior slot to the exact reference."""
    times = [start+(end-start)*i/31 for i in range(32)]
    times[-1] = end
    indices = [round(i*31/15) for i in range(16)]
    if ref is not None and start < ref < end:
        slot = min(range(1,31), key=lambda i: abs(times[i]-ref))
        times[slot] = ref
        near = min(range(1,15), key=lambda j: abs(indices[j]-slot))
        indices[near] = slot
    require(all(x < y for x,y in zip(times,times[1:])) and
            indices == sorted(set(indices)) and len(indices) == 16, "sampling")
    return times, indices


def inventory(table, paths):
    # Use only the public columns. The answer column is consumed after selection.
    records, excluded = {}, Counter()
    columns = ("type","videoID","question","options")
    for i, row in enumerate(table.read(columns=list(columns)).to_pylist()):
        if row["type"] not in TYPES:
            continue
        try:
            item = candidate(i,row)
            require(item["videoID"] in paths, "missing_video")
        except ValueError as err:
            excluded[row["type"]+"/"+str(err)] += 1
            continue
        records[i] = (item, row)
    return records, dict(excluded)


def ranked(items, typ):
    return sorted((r for r in items if r["type"] == typ),
                  key=lambda x:(x["source_hash"],x["fingerprint"],x["id"]))


def metadata(stream, item):
    require(stream.duration and stream.duration > 0 and stream.average_rate, "no_duration")
    fps = float(stream.average_rate)
    duration = float(stream.duration*stream.time_base)
    require(0 < fps < 500 and math.isfinite(duration), "no_rate")
    # DSR box coordinates refer to a 640 x 360 canvas.
    require(stream.width*9 == stream.height*16, "aspect_ratio")
    require(item["end"] <= duration + .05, "short_clip")
    times, _ = sampled_times(item["start"], item["end"], item["ref"])
    require(min(b-a for a,b in zip(times,times[1:])) * fps >= 1, "short_interval")
    return dict(fps=fps, duration=duration, width=stream.width, height=stream.height,
                start_pts=stream.start_time or 0, time_base=str(stream.time_base))


def probe(item, path):
    import av
    require(path.is_file() and path.stem==item["videoID"], "missing_path")
    with av.open(str(path)) as media:
        require(len(media.streams.video) == 1, "stream_count")
        info = metadata(media.streams.video[0], item)
    return dict(item, **info, nbytes=path.stat().st_size)


def extract(item, path):
    """Seek to a preceding keyframe, then choose the nearest actual presentation times."""
    import av
    desired, subset = sampled_times(item["start"],item["end"],item["ref"])
    frames = []
    with av.open(str(path)) as media:
        stream = media.streams.video[0]
        info = metadata(stream,item)
        require(all(item[k] == value for k,value in info.items()) and
                path.stat().st_size == item["nbytes"], "metadata_changed")
        stream.codec_context.thread_count = 1
        zero = item["start_pts"]
        if desired[0] > 0:
            media.seek(zero + int(desired[0]/stream.time_base), stream=stream, backward=True)
        last = None

        def keep(pair):
            t, frame = pair
            require(not frames or t > frames[-1][0], "duplicate_pts")
            require(abs(t-desired[len(frames)]) <= max(.055, 1.1/item["fps"]), "timestamp_drift")
            image = frame.reformat(width=640,height=360,format="rgb24").to_image()
            buf = BytesIO()
            image.save(buf, format="PNG", compress_level=1)
            frames.append((t,buf.getvalue()))

        for frame in media.decode(stream):
            if frame.pts is None:
                continue
            now = float((frame.pts-zero)*stream.time_base)
            require(last is None or now >= last[0], "nonmonotone_pts")
            while len(frames) < 32 and desired[len(frames)] <= now:
                target = desired[len(frames)]
                keep(last if last and target-last[0] <= now-target else (now,frame))
            if len(frames) == 32:
                break
            last = (now,frame)
        if len(frames)==31 and last:
            keep(last)
    require(len(frames) == 32, "missing_pts")
    return frames, subset


def inspect_one(args):
    item, path, plan, decode = args
    import av
    t0 = time.monotonic()
    try:
        if "nbytes" not in item:
            item = probe(item,path)
        if not decode:
            return item,None
        pairs, subset = extract(item,path)
    except (OSError,ValueError,EOFError,av.error.FFmpegError) as err:
        reason = type(err).__name__ if type(err) is not ValueError else str(err)
        return None,reason
    # Disk failures must abort; they are not sample exclusions.
    media = digest(path)
    root = plan/"frames"/item["fingerprint"]
    root.mkdir(parents=True)
    refs = []
    for i,(stamp,buf) in enumerate(pairs):
        name = root/f"{i:02d}.png"
        with name.open("xb") as out:
            out.write(buf)
        refs.append(dict(time=stamp,sha=sha256(buf).hexdigest(),path=name.relative_to(plan).as_posix()))
    return item,dict(frames=refs,indices=subset,media=media,
                     decode_save_s=time.monotonic()-t0)


def take(pool, source, count, paths, plan, decode, excluded):
    """Accept by hash rank, never by worker completion or model result."""
    chosen = []
    while len(chosen) < count:
        args = []
        for _ in range(min(4, count-len(chosen))):
            item = next(source, None)
            if item is None:
                break
            args.append((item,Path(paths[item["videoID"]]),plan,decode))
        if not args:
            break
        for arg,(item,details) in zip(args,pool.map(inspect_one,args)):
            if item is None:
                excluded.append(dict(id=arg[0]["id"],reason=details,type=arg[0]["type"],
                                     stage="decode" if decode else "metadata"))
                continue
            chosen.append((item,details))
        if decode:
            print(args[0][0]["type"],len(chosen),"/",count,"accepted",flush=True)
    return chosen


def distinct(records,typ,used,excluded):
    for item in ranked([v[0] for v in records.values()],typ):
        if item["source"] in used:
            excluded.append(dict(id=item["id"],type=typ,reason="source",stage="dedup"))
            continue
        used.add(item["source"])
        yield item


def load_lock(frozen, identity):
    seal = read(frozen/"labels.seal.json")
    require(seal["split"]=="dev" and seal["files"]["split.json"]==digest(frozen/"split.json"),
            "dev split seal changed")
    prior = read(frozen/"split.json")
    require(prior["identity"] == identity, "dev inputs or code changed")
    return prior["pools"]


def choose(records,paths,plan,split,frozen,identity):
    used, excluded, picked = set(), [], {}
    pools = {} if split=="dev" else load_lock(frozen,identity)
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Scarcer fixed-camera questions have priority over mobile-camera questions.
        for typ in ("abs_dir","rel_dir"):
            if split=="dev":
                stream = distinct(records,typ,used,excluded)
            else:
                for item in pools[typ]["hold"]:
                    base = records[item["id"]][0]
                    require(all(item[k]==v for k,v in base.items()), "hold record changed")
                stream = iter(pools[typ]["hold"])
            picked[typ] = take(pool,stream,SIZE[split],paths,plan,True,excluded)
            require(len(picked[typ])==SIZE[split],typ+" has insufficient decoded sources")
            if split=="dev":
                held = take(pool,stream,SIZE["hold"]+RESERVE,paths,plan,False,excluded)
                require(len(held)>=SIZE["hold"],typ+" has insufficient hold candidates")
                pools[typ] = dict(dev=[r for r,_ in picked[typ]],hold=[r for r,_ in held])
                print(typ,"locked",len(held),"hold candidates",flush=True)
    total = [row for typ in TYPES for p in pools[typ].values() for row in p]
    require(len(set(r["source"] for r in total))==len(total),"duplicate source")
    return [z for typ in TYPES for z in picked[typ]], pools, excluded


def join_rows(picks,records,answers,split):
    n = SIZE[split]
    require(len(picks)==len(answers)==2*n and n%2==0, "bad sample size")
    public, labels, audit = [],[],[]
    for i, ((item,media),answer) in enumerate(zip(picks,answers)):
        idx = item["id"]
        base,row = records[idx]
        donor = (i//n)*n + (i+n//2)%n
        require(base["type"]==TYPES[i//n] and base["source"]!=picks[donor][0]["source"],
                "wrong donor class or source")
        require(answer in tuple("ABCD"), "invalid label")
        public.append(dict(question=row["question"],options=[x[3:] for x in row["options"]],
                           frames=media["frames"],indices=media["indices"],donor=donor))
        labels.append(dict(id=idx,source=base["source"],type=base["type"],gold="ABCD".index(answer)))
        audit.append(dict(id=idx,media_sha256=media["media"],decode_save_s=media["decode_save_s"]))
    return public,labels,audit


def seal(plan,split,identity,public,labels):
    names = []
    for name, rows in (("public",public),("labels",labels)):
        file = name+".jsonl"
        with (plan/file).open("x") as f:
            for row in rows:
                print(json.dumps(row,sort_keys=True,allow_nan=False),file=f)
        names.append(file)
        if name=="labels":
            names.extend(["public.seal.json","split.json"])
        write(plan/(name+".seal.json"),dict(n=len(rows),split=split,seed=SEED,code=identity["code"],
              train=TRAIN,files={k:digest(plan/k) for k in names}))


def prepare(data,plan,split,frozen):
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    start = time.monotonic()
    require((split=="hold")==bool(frozen), "only hold must specify --frozen DEV_PLAN")
    source = data/"data/train_qa_pairs.parquet"
    index = data/"video_paths.json"
    require(digest(source)==TRAIN, "incorrect DSR training snapshot")
    paths = read(index)
    identity = dict(train=TRAIN,seed=SEED,code=digest(Path(__file__)),index=digest(index),
                    decoders={k:version(k) for k in ("av","pyarrow","pillow")})
    table = pq.ParquetFile(source)
    records,counts = inventory(table,paths)
    plan.mkdir()
    picks,pools,excluded = choose(records,paths,plan,split,frozen,identity)
    selected = [r["id"] for r,_ in picks]
    # The file is one row group. Project the answer column to selected row IDs
    # in Arrow before converting any answer to Python. No answers in inventory.
    answers = ds.dataset(str(source), format="parquet").take(selected, columns=["answer"])["answer"].to_pylist()
    public,labels,audit = join_rows(picks,records,answers,split)
    manifest = dict(identity=identity,split=split,rows=table.metadata.num_rows,
                    inventory_exclusions=counts,exclusions=excluded,pools=pools,
                    selected=selected,media=audit,
                    dev_seal=digest(frozen/"labels.seal.json") if frozen else None)
    write(plan/"split.json",manifest)
    seal(plan,split,identity,public,labels)
    print(split,len(public),"questions",len(public)*32,"frames",
          len(excluded),"exclusions",round(time.monotonic()-start,1),"seconds")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("plan",type=Path)
    parser.add_argument("--split",required=True,choices=("dev","hold"))
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    prepare(args.data,args.plan,args.split,args.frozen)
