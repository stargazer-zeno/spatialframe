"""MQ187 stream validation, alignment and view recovery. Run with unittest discover."""
from fractions import Fraction
import importlib.util
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq187_video as video
from mq187_data import synced, same, validate_pts
from mq187_capture import measure, recover, code, digest, dump


class Video(unittest.TestCase):
    def bundle(self,items):
        file = io.BytesIO()
        with tarfile.open(fileobj=file,mode="w:gz") as fp:
            for path,b in items:
                h = tarfile.TarInfo(name=path)
                h.size = len(b)
                fp.addfile(h,io.BytesIO(b))
        file.seek(0)
        return file

    def rows(self):
        clips = [("p",str(i)) for i in range(9)]
        tag = bytes.fromhex("1a45dfa3")
        return clips,[(name,tag+bytes([i])) for i in reversed(range(9)) for name in video.names(clips[i])]

    def test_reorder(self):
        clips,items = self.rows()
        result = list(video.pairs(self.bundle(items),clips))
        self.assertEqual([(i,b[0][-1]) for i,b in result],[(i,i) for i in range(1,9)])

    def test_corrupt(self):
        clips,items = self.rows()
        for rows in ([items[0]]+items,items[1:],[(items[0][0],b"xyz")]+items[1:]):
            with self.assertRaises(ValueError):
                list(video.pairs(self.bundle(rows),clips))

    def test_range_reuse(self):
        def block(path,offset,online):
            return bytes([offset])*4,offset
        with patch.object(video,"BLOCK",4),patch.object(video,"read_block",side_effect=block) as call:
            with video.ThreadPoolExecutor(max_workers=3) as pool:
                r = video.Prefix(Path("."),pool)
                same([len(r.read(3)),len(r.read(3)),len(r.read(4))],[3,1,4])
                same(r.rows,[0,4])
            self.assertEqual(call.call_count,4)

    def test_internal_sync(self):
        a = dict(count=4,size=[1,1],ticks=[0,20,40,60],unit="1/1000")
        synced([a,a.copy()])
        with self.assertRaises(ValueError):
            synced([a,dict(a,ticks=[0,21,40,60])])

    def test_time_jump(self):
        with self.assertRaises(ValueError):
            validate_pts([2,22,46],Fraction(1,1000),3)

    def test_recover(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/"clip3.a1"
            p.mkdir()
            (p/"pair0.npz").write_bytes(b"x")
            self.assertIsNone(recover(root,3,{}))
            q = root/"clip3.a2"
            q.mkdir()
            for name in ("pair0.npz","pair1.npz","trace.npz","work.json","config.json"):
                (q/name).write_bytes(b"x")
            dump(q/"seal.json",dict(images=2,key={},clip=3,code=code(),
                                    files={a.name:digest(a) for a in q.iterdir()}))
            self.assertEqual(recover(root,3,{}),q)
            with self.assertRaises(ValueError):
                recover(root,3,dict(seed=3))
            (q/"pair1.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                recover(root,3,{})


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch comparison")
class Local(unittest.TestCase):
    def test_reflect(self):
        import torch
        z = np.tile(np.arange(1,25,dtype=np.float32),(12,1))
        xy = np.array([[4,3],[18,3],[7,7],[13,7]])
        r = measure(torch,np.stack([z,z[:,::-1]]),xy,"cpu")
        same(r["stable"],[[1,-1,-1,-1]]*2)
        r = measure(torch,np.stack([z,z]),xy,"cpu")
        same(r["stable"],0)

    def test_half_window(self):
        import torch
        z = np.ones((400,400),dtype=np.float32)
        z[298:303,198:203] = 2
        xy = np.array([[200,100],[270,100],[200,300],[270,300]])
        r = measure(torch,np.stack([z,z[:,::-1]]),xy,"cpu")
        same(r["stable"][:,0],[0,1])
