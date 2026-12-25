"""Synthetic MQ15 selection, timeline, isolation and seal tests. Use unittest discover."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq15_video as m


def row(i=0, typ="abs_dir", stamp=8.7):
    perspective = (f"from the perspective of camera at {stamp}s" if typ=="abs_dir"
                   else "following the perspective of camera")
    text = (f"Between 2.6s and 14.2s, {perspective}, how does the direction of "
            "red car with initial bounding box coordinates [50,35,124,210] to "
            "car with initial bounding box coordinates [213,100,640,360] change?")
    return dict(question=text,type=typ,videoID=f"prefix_{i}_420",
                options=[c+". (1) "+k for c,k in zip("ABCD",("Up","Left","Front","Right"))])


def fake_item(i,typ):
    r = row(i,typ)
    return m.candidate(i,r), r


class VideoProtocol(unittest.TestCase):
    def test_question_only(self):
        r = row(7)
        a = m.candidate(3,r)
        self.assertEqual((a["ref"],a["source"],a["start"]),(8.7,"prefix_7",2.6))
        self.assertEqual(a,m.candidate(3,dict(r,answer="D")))
        self.assertIsNone(m.candidate(4,row(7,"rel_dir"))["ref"])
        for bad in (row(stamp=41),dict(r,options=["A. X"]*4),
                    dict(r,question=r["question"].replace("640","641")),
                    dict(r,question=r["question"].replace("initial","final"))):
            with self.assertRaises(ValueError):
                m.candidate(3,bad)

    def test_reference_and_endpoints_are_pinned(self):
        for t in [None,2.6,2.7,5.3,13.8,14.1,14.2]:
            times, subset = m.sampled_times(2.6,14.2,t)
            self.assertEqual(len(set(times)),32)
            self.assertEqual(len(set(subset)),16)
            self.assertEqual([times[i] for i in (subset[0],subset[-1])],[2.6,14.2])
            if t is not None:
                self.assertIn(t,[times[j] for j in subset])

    def test_reject_temporally_insufficient_clip(self):
        from types import SimpleNamespace
        s = SimpleNamespace(duration=15,average_rate=30,time_base=1,
                            width=1280,height=720,start_time=0)
        item = m.candidate(7,row(7))
        self.assertEqual(m.metadata(s,item)["width"],1280)
        for change in [dict(duration=12),dict(average_rate=1),dict(width=360)]:
            with self.assertRaises(ValueError):
                m.metadata(SimpleNamespace(**{**vars(s),**change}),item)

    def test_rank_distinct_across_types(self):
        d = {i:fake_item(i,"abs_dir") for i in range(6)}
        d.update({i+10:fake_item(i,"rel_dir") for i in range(4,10)})
        a = list(m.distinct(d,"abs_dir",set(),[]))
        b = list(m.distinct(dict(reversed(list(d.items()))),"abs_dir",set(),[]))
        self.assertEqual(a,b)
        used, excluded = set(),[]
        x = list(m.distinct(d,"abs_dir",used,excluded))
        y = list(m.distinct(d,"rel_dir",used,excluded))
        self.assertEqual((len(x),len(y),len(excluded)),(6,4,2))
        self.assertEqual(len(used),10)

    def test_replacement_does_not_reach_past_quota(self):
        already = []
        def inspect(args):
            a,_,_,flag = args
            already.append((a["id"],flag))
            return (None,"bad") if a["id"] in (1,3) else (a,None)
        seq = [fake_item(i,"rel_dir")[0] for i in range(10)]
        paths = {a["videoID"]:"unused" for a in seq}
        exclusions = []
        with ThreadPoolExecutor(max_workers=2) as pool, patch.object(m,"inspect_one",inspect):
            out = m.take(pool,iter(seq),4,paths,None,False,exclusions)
        self.assertEqual([a["id"] for a,_ in out],[0,2,4,5])
        self.assertEqual(sorted(already),[(i,False) for i in range(6)])
        self.assertEqual([e["id"] for e in exclusions],[1,3])

    def test_unlabelled_hold_and_hash_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            identity = {"code":"mock"}
            m.write(root/"split.json",dict(identity=identity,pools={"foo":1}))
            m.seal(root,"dev",identity,[{"options":["a"]}],[{"gold":0}])
            self.assertEqual(m.load_lock(root,identity),{"foo":1})
            for file,h in m.read(root/"labels.seal.json")["files"].items():
                self.assertEqual(m.digest(root/file),h)
            self.assertEqual(list(m.read(root/"public.seal.json")["files"]),["public.jsonl"])
            with (root/"split.json").open("a") as f:
                f.write(" ")
            with self.assertRaisesRegex(ValueError,"seal"):
                m.load_lock(root,identity)

    def test_option_order_and_donor(self):
        n = m.SIZE["dev"]
        records = {i:fake_item(i,m.TYPES[i//n]) for i in range(2*n)}
        card = dict(frames=[],indices=[],media="checksum",decode_save_s=.2)
        picked = [(r,card) for r,_ in records.values()]
        inputs,y,_ = m.join_rows(picked,records,["C"]*len(picked),"dev")
        inputs2,y2,_ = m.join_rows(picked,records,["A"]*len(picked),"dev")
        self.assertEqual(inputs,inputs2)
        self.assertNotEqual(y,y2)
        for i,x in enumerate(inputs):
            self.assertEqual(set(x),{"question","options","frames","indices","donor"})
            self.assertEqual(y[i]["gold"],2)
            self.assertEqual(x["options"][2],"(1) Front")
            j = x["donor"]
            self.assertEqual(inputs[j]["donor"],i)
            self.assertEqual(y[i]["type"],y[j]["type"])
            self.assertNotEqual(y[i]["source"],y[j]["source"])
