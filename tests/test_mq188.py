"""Exercise range boundaries, atomic clip recovery and paired statistics via unittest."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq188_fetch as fetch
import mq188_media as media
from mq188_data import indices, same
from mq188_bank import lookup, TERNARY
from mq188_summary import by_person, interval


class Transfers(unittest.TestCase):
    def test_gaps(self):
        self.assertEqual(list(fetch.batches([1,2,4,5,6],2)),[[1,2],[4,5],[6]])

    def test_last(self):
        n = fetch.TOTAL%fetch.BLOCK
        self.assertEqual(fetch.details(fetch.COUNT-1,b"x"*n)["end"],fetch.TOTAL-1)
        with self.assertRaises(ValueError):
            fetch.details(fetch.COUNT-1,b"x"*(n+1))

    def test_content_range(self):
        headers = f"HTTP/2 206\nContent-range: bytes 1-3/{fetch.TOTAL}".encode()
        self.assertEqual(fetch.response(b"abc",headers,1,3),b"abc")
        for b,start in ((b"xy",1),(b"xxx",3)):
            with self.assertRaises(ValueError):
                fetch.response(b,headers,start,start+2)

    def test_splitting(self):
        with tempfile.TemporaryDirectory() as t,patch.object(fetch,"BLOCK",4), \
                patch.object(fetch,"request",return_value=b"abcdefg") as req, \
                patch.object(fetch,"TOTAL",7),patch.object(fetch,"COUNT",2):
            p = Path(t)
            self.assertEqual(fetch.fetch(p,[0,1]),7)
            self.assertEqual(fetch.missing(p),[])
            self.assertEqual(req.call_count,1)
            self.assertEqual(fetch.verified(p,1)[0],b"efg")
            fetch.part(p,1)[0].write_bytes(b"xyz")
            with self.assertRaises(ValueError):
                fetch.missing(p)

    def test_orphan(self):
        with tempfile.TemporaryDirectory() as t,patch.object(fetch,"BLOCK",4), \
                patch.object(fetch,"request",return_value=b"abcd"):
            p = Path(t)
            part,meta = fetch.part(p,0)
            part.write_bytes(b"zzzz")
            with self.assertRaises(ValueError):
                fetch.fetch(p,[0])
            self.assertFalse(meta.exists())
            self.assertEqual(part.read_bytes(),b"zzzz")

    def test_exclusive(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/"a"
            fetch.publish(p,b"v1")
            with self.assertRaises(FileExistsError):
                fetch.publish(p,b"v2")
            self.assertEqual(p.read_bytes(),b"v1")


class Recovery(unittest.TestCase):
    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)
            d = media.attempt(f,31)
            (d/"partial").write_bytes(b"x")
            self.assertIsNone(media.resume(f,31,{},8))
            e = media.attempt(f,31)
            self.assertNotEqual(d,e)
            (e/"done").write_bytes(b"xyz")
            media.finish(e,31,8,dict(seed=7))
            self.assertEqual(e,media.resume(f,31,dict(seed=7),8,True)[0])
            for key,n in ((dict(seed=8),8),(dict(seed=7),6)):
                with self.assertRaises(ValueError):
                    media.resume(f,31,key,n)
            (e/"done").write_bytes(b"abc")
            with self.assertRaises(ValueError):
                media.resume(f,31,dict(seed=7),8,True)
            self.assertTrue((d/"partial").exists())

    def test_noncontiguous(self):
        data = dict(counts=np.full(390,77),clip=np.array([0,0,31,31]),frame=np.array([0,50,0,50]),
                    subject=np.array([0,0,1,1]))
        same(indices(data,31)[1],[False]*4+[True]*4)
        data["subject"][-1] = 0
        with self.assertRaises(AssertionError):
            indices(data,31)

    def test_ternary(self):
        x = np.tile(np.arange(9)[None,:,None],(9,1,2))
        same(lookup(x,TERNARY)[:,0],np.arange(9))
        with self.assertRaises(ValueError):
            lookup(x,TERNARY*2)


class Counts(unittest.TestCase):
    def example(self,full=True):
        y = np.ones((4,2),int)
        p = np.repeat(y[:,:,None],12,axis=2)
        p[0,0,0] = -1
        p[1,0,1] = -1
        p[0,1,7] = 0
        return by_person(p,y,y,y,np.array([0,1,1,1]),np.ones(4,bool),np.zeros(4,bool),full)

    def test_macro(self):
        r = self.example()["reverse"]
        self.assertEqual(r["pooled"]["both"][:2],[3,3])
        self.assertAlmostEqual(r["all"]["comparisons"]["D-C"]["macro_pp"],100/3)
        self.assertAlmostEqual(r["omit_first"]["comparisons"]["D-C"]["macro_pp"],-100/3)

    def test_empty(self):
        self.assertIsNone(self.example()["same"]["all"]["comparisons"]["D-C"]["macro_pp"])

    def test_common(self):
        r = self.example()["all"]["all"]["comparisons"]
        self.assertEqual(r["D-A_common"]["times"],3)
        self.assertEqual(r["D-A_common"]["people"],1)
        self.assertEqual(r["D-A"]["people"],2)
        self.assertIsNone(r["D-A_common"]["ci_pp"])

    def test_interval(self):
        self.assertIsNone(interval([10,20],False))
        self.assertEqual(interval([10,20],True),[10.,20.])
        self.assertIsNone(self.example(False)["reverse"]["all"]["comparisons"]["D-C"]["ci_pp"])
