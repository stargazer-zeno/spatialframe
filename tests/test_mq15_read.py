"""Synthetic CPU tests for MQ15 aggregate publication and fail-closed scoring.

Run unittest discover -s tests -p 'test_mq15_read.py'. All plans and dual
prediction archives use generated JSON in temporary directories.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq15_read as read
from mq8_data import digest, dump
from mq15_read import ARMS, N, REVISIONS, SEED, around, video


def lines(path, rows):
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def synthetic_around(split):
    folders, images = {}, {}
    for i in range(27):
        source = f"private/folder-{i}"
        folders[source] = {}
        for head in around.VIEWS:
            paths = [f"{source}/{head}-{k}" for k in range(3)]
            for path in paths:
                images[path] = dict(folder=source, path=path, sha=video.token(path),
                                    rgb=video.token(path), size=(16,16))
            entries = {}
            for v in (1,2):
                for turn in around.TURNS:
                    q = ("Based on these three images (image 1, 2, and 3) showing the same scene "
                         f"from different viewpoints ({head}, left, and right): If I am standing at "
                         "the same spot and facing the same direction as shown "
                         f"in image {v+1}, then I turn {turn} and go straight, private question?")
                    entries[v,turn] = (f"{i}-{head}-{v}-{turn}", q, list("wxyz"))
            folders[source][head] = paths, entries
    return around.build(folders, images, split)


def synthetic_video(plan, split, meta):
    pool = {t:{} for t in video.TYPES}
    questions, public, labels, audit = {}, [], [], []
    for typ in video.TYPES:
        for subset,size in video.SIZE.items():
            pool[typ][subset] = []
            for _ in range(size):
                idx = len(questions)
                q = "private question " + str(idx)
                questions[idx] = q
                vid = f"private/source-{idx}_0"
                item = dict(id=idx, type=typ, source=vid[:-2], videoID=vid,
                            fingerprint=video.token(vid,q,list("wxyz")), start=0., end=31., ref=None)
                pool[typ][subset].append(item)
    n = video.SIZE[split]
    for j,t in enumerate(video.TYPES):
        for i,item in enumerate(pool[t][split]):
            idx = item["id"]
            frames = [dict(time=k, path=f"private/{idx}/{k}", sha=video.token(idx,k)) for k in range(32)]
            public.append(dict(question=questions[idx], options=list("wxyz"), frames=frames,
                               indices=video.sampled_times(0,31,None)[1], donor=j*n+(i+n//2)%n))
            labels.append(dict(id=idx, type=t, source=item["source"]))
            audit.append(dict(id=idx, media_sha256=video.token(idx), decode_save_s=.1))
    dev = plan.parents[2]/"dev"/"video"/"plan"
    manifest = dict(identity=dict(meta,index=video.token("index"),
                    decoders=dict(av="1",pyarrow="2",pillow="3")), pools=pool, split=split,
                    selected=[r["id"] for r in labels], media=audit,
                    dev_seal=digest(dev/"labels.seal.json") if split=="hold" else None)
    return public, labels, manifest


def archive(stage, model):
    task, split = stage.name, stage.parent.name
    n, modes = N[task][split], ARMS[task]
    root = stage/"gpu"/model
    root.mkdir(parents=True)
    cfg = dict(batch=4, split=split, seed=SEED, model=model, revision=REVISIONS[model],
               labels=list("ABCD"), tokens=[[i] for i in range(4)], pixels=read.LIMITS[task],
               code=read.code("infer"), renderer=read.code("inputs"), arms=modes, task=task,
               dtype="bfloat16", host="private-host", pid=123456789, jobs=digest(stage/"plan/public.jsonl"),
               device="Synthetic Card", python="3.11.3 (private/path)", pillow="9.0",
               transformers="5.0", torch="2.10+cu123")
    if model == next(iter(REVISIONS)):
        cfg.update(throttle=3., memory_fraction=.5)
    dump(root/"config.json", cfg)
    rows, costs = [], {}
    for start in range(0, n, 4):
        for mode in modes:
            text = mode in ("text","options","template","text_no_box")
            costs[mode] = dict(n=n, input_tokens=3*n, visual_tokens=0 if text else n, seconds=1.)
            for i in range(start,start+4):
                predicted = i%4 if mode not in ("text","wrong") else (i+1)%4
                z = [int(a==predicted) for a in range(4)]
                if mode == "roll":
                    z = z[1:] + z[:1]
                rows.append(dict(index=i, mode=mode, scores=z))
    lines(root/"logits.jsonl", rows)
    dump(root/"cost.json", costs)
    dump(root/"throughput.json", dict(seconds=1., estimated_total_s=100.,
                                      contexts=4*len(modes), visual_tokens=12))
    seal = dict(n=len(rows), elapsed=50., peak=1000, input_tokens=3*len(rows),
                visual_tokens=sum(r["visual_tokens"] for r in costs.values()),
                files={k:digest(root/k) for k in read.RUN_FILES})
    if "throttle" in cfg:
        seal["rest"] = 30.
    dump(root/"seal.json", seal)


def fixture(base, task="video", split="dev", only_plan=False):
    stage = base/split/task
    plan = stage/"plan"
    plan.mkdir(parents=True)
    meta = dict(train=read.TRAIN[task], code=read.code(task), seed=SEED)
    if task=="around":
        rows, labels, manifest = synthetic_around(split)
    else:
        rows, labels, manifest = synthetic_video(plan, split, meta)
    lines(plan/"public.jsonl", rows)
    lines(plan/"labels.jsonl", [dict(r,gold=i%4) for i,r in enumerate(labels)])
    dump(plan/"split.json", manifest)
    for name,files in (("public",("public.jsonl",)), ("labels",read.PLAN_FILES)):
        dump(plan/(name+".seal.json"), dict(meta, n=len(rows), split=split,
             files={k:digest(plan/k) for k in files}))
    if not only_plan:
        for model in REVISIONS:
            archive(stage, model)
    return stage


def alter(file, key, value, seal_file=None):
    data = json.loads(file.read_text())
    data[key] = value
    file.write_text(json.dumps(data))
    if seal_file:
        seal = json.loads(seal_file.read_text())
        seal["files"][file.name] = digest(file)
        seal_file.write_text(json.dumps(seal))


class TestRead(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    def test_video_cli_roll_and_donor_reindex(self):
        stage = fixture(self.base)
        out = self.base/"new.json"
        subprocess.run([sys.executable,"-B",read.__file__,"video",stage,out], check=True,
                       capture_output=True)
        text = out.read_text()
        for private in ("private", "123456789", str(self.base), "question", "host"):
            self.assertNotIn(private, text)
        data = json.loads(text)
        self.assertEqual(set(data["gate"]),set(video.TYPES))
        self.assertEqual(len(data["inputs"]),5)
        self.assertEqual(data["hashes"]["read"],digest(Path(read.__file__)))
        for j,model in enumerate(REVISIONS):
            result = data["models"][model]
            self.assertEqual(result["cost"]["rest"],0 if j else 30)
            self.assertEqual(result["cost"]["n"],64*len(ARMS["video"]))
            for typ in video.TYPES:
                report = result["strata"][typ]
                self.assertEqual(report["donor_links"]["components"],16)
                self.assertEqual(report["consistency"]["roll"]["same"],32)
                for arm in ("full","roll","full_roll","swap","full_swap"):
                    self.assertEqual(report["arms"][arm]["correct"],32)
                self.assertEqual(data["gate"][typ],dict(visual=True,method=False))

    def test_around_hold(self):
        data = read.score("around",fixture(self.base,"around","hold"))
        self.assertEqual(data["gate"]["around"],dict(visual=True,method=None))
        for model in data["models"].values():
            result = model["strata"]["around"]
            self.assertEqual(result["pairs"]["roll"]["all"]["both"],36)
            self.assertEqual(result["sources"],9)

    def test_bad_second_run_never_opens_answers(self):
        stage = fixture(self.base)
        root = stage/"gpu"/list(REVISIONS)[1]
        seal = root/"seal.json"
        saved = {p:p.read_bytes() for p in root.iterdir()}
        with patch.object(read,"load_labels") as labels:
            for name,key,value in (("config","revision","changed"),("config","renderer","changed"),
                                   ("config","jobs","changed"),("config","code","changed"),
                                   ("cost","full",{}),("throughput","contexts",-1),
                                   ("seal","input_tokens",0),("seal","peak",float("inf"))):
                with self.subTest(name=name,key=key):
                    path = root/(name+".json")
                    alter(path,key,value,seal if path!=seal else None)
                    with self.assertRaises((ValueError,KeyError)):
                        read.score("video",stage)
                    path.write_bytes(saved[path])
                    seal.write_bytes(saved[seal])
            logits = root/"logits.jsonl"
            for fault in ("digest","order","missing","nan","boolean"):
                with self.subTest(fault=fault):
                    rows = list(map(json.loads, saved[logits].splitlines()))
                    if fault in ("digest","order"):
                        rows[-1],rows[-2] = rows[-2],rows[-1]
                    elif fault=="missing":
                        rows.pop()
                    else:
                        rows[-1]["scores"][0] = float("nan") if fault=="nan" else True
                    lines(logits,rows)
                    if fault != "digest":
                        alter(seal,"files",{k:digest(root/k) for k in read.RUN_FILES})
                    with self.assertRaises(ValueError):
                        read.score("video",stage)
            labels.assert_not_called()

    def test_scoring_manifest_and_all_files_bound(self):
        stage = fixture(self.base)
        seal = stage/"plan"/"labels.seal.json"
        original = json.loads(seal.read_text())
        for k in ("seed","split","code","train","n"):
            with self.subTest(key=k), self.assertRaises(ValueError):
                seal.write_text(json.dumps({**original,k:"changed"}))
                read.score("video",stage)
        for k in read.PLAN_FILES:
            with self.subTest(file=k), self.assertRaises(ValueError):
                files = {**original["files"],k:"b"*64}
                seal.write_text(json.dumps(dict(original,files=files)))
                read.score("video",stage)

    def test_sleep_budget(self):
        self.assertTrue(read.budget_ok(6000,3600))
        self.assertTrue(read.budget_ok(3600,0))
        for wall, rest in ((3601,0),(7201,6000),(5500,1000),(5000,5001),(1,-1)):
            self.assertFalse(read.budget_ok(wall,rest))
        stage = fixture(self.base)
        root = stage/"gpu"/next(iter(REVISIONS))
        path, seal = root/"throughput.json",root/"seal.json"
        alter(path,"seconds",16.,seal)
        alter(path,"estimated_total_s",3700.,seal)
        with self.assertRaises(ValueError):
            read.score("video",stage)
        alter(path,"estimated_rest_s",180.,seal)
        with patch.object(read,"summarize",return_value={"gate":dict(visual=False,method=False)}):
            self.assertEqual(read.score("video",stage)["n"],64)
        alter(path,"estimated_rest_s",2500.,seal)
        with self.assertRaises(ValueError):
            read.score("video",stage)

    def test_development_build_is_split_specific(self):
        dev = fixture(self.base)
        hold = fixture(self.base,"video","hold")
        for stage in (dev,hold):
            for model in REVISIONS:
                root = stage/"gpu"/model
                alter(root/"config.json","code",read.DEV_INFER,root/"seal.json")
                with self.assertRaises(ValueError):
                    read.score("video",stage)
                break
            root = stage/"gpu"/list(REVISIONS)[1]
            alter(root/"config.json","code",read.DEV_INFER,root/"seal.json")
            if stage==hold:
                with self.assertRaises(ValueError):
                    read.score("video",stage)
            else:
                with patch.object(read,"summarize",return_value={"gate":dict(visual=False,method=False)}):
                    self.assertEqual(read.score("video",stage)["hashes"]["infer"],read.DEV_INFER)

    def test_hold_locks_dev_pool(self):
        dev = fixture(self.base,only_plan=True)
        stage = fixture(self.base,"video","hold")
        with patch.object(read,"summarize",return_value={"gate":dict(visual=False,method=False)}):
            self.assertEqual(read.score("video",stage)["n"],192)
        alter(dev/"plan"/"split.json","pools",{})
        with self.assertRaises(ValueError):
            read.score("video",stage)


if __name__=="__main__":
    unittest.main()
