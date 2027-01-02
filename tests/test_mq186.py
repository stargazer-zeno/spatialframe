"""MQ186 stream validation, alignment and view recovery. Run with unittest discover."""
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
import mq186_video as video
from mq186_data import validate_pts, project, same
from mq186_capture import measure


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

    def test_selection(self):
        a,b = video.names(("p","c"))
        tag = bytes.fromhex("1a45dfa3")
        f = self.bundle([("../unrelated",b"z"),(b,tag+b"r"),(a,tag+b"l")])
        same(video.select(f,("p","c")),[tag+b"l",tag+b"r"])

    def test_duplicate(self):
        entry = (video.names(("p","c"))[0],bytes.fromhex("1a45dfa3"))
        with self.assertRaises(ValueError):
            video.select(self.bundle([entry,entry]),("p","c"))

    def test_cache(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(video,"BLOCK",4), \
                patch.object(video,"request",return_value=b"abcd") as request:
            root = Path(folder)
            self.assertEqual(video.Stream(root,True).read(3),b"abc")
            self.assertEqual(video.Stream(root,False).read(4),b"abcd")
            self.assertEqual(request.call_count,1)
            next(root.glob("*.part")).write_bytes(b"abcd"[::-1])
            with self.assertRaises(ValueError):
                video.Stream(root,False).read(4)

    def test_offset(self):
        self.assertLess(validate_pts([17,37,57],Fraction(1,1000),3),1e-10)

    def test_dropped(self):
        with self.assertRaises(ValueError):
            validate_pts([0,20,60],Fraction(1,1000),3)

    def test_camera(self):
        K = np.repeat(np.eye(3)[None],2,axis=0)
        E = np.repeat(np.eye(3,4)[None],2,axis=0)
        E[1,0,3] = -2
        uv = project(np.array([[[4.,6.,2.]]]),K,E)
        same(uv[0,:,0],[[2,3],[1,3]])

    def test_behind(self):
        with self.assertRaises(ValueError):
            project(np.zeros((1,1,3)),np.eye(3)[None],np.eye(3,4)[None])


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch comparison")
class Local(unittest.TestCase):
    def test_reflect(self):
        import torch
        z = np.tile(np.arange(1,25,dtype=np.float32),(12,1))
        xy = np.array([[4,3],[18,3],[7,7],[13,7]])
        r = measure(torch,np.stack([z,z[:,::-1]]),xy,"cpu")
        same(r["stable"],[1,-1,-1,-1])
        r = measure(torch,np.stack([z,z]),xy,"cpu")
        same(r["stable"],0)
