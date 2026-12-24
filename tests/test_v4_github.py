"""Git-only integrity checks. Use unittest discovery without model loading.

Exercise actual frozen geometry and malformed order or digest fixtures.
"""
import gzip
from hashlib import sha256
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from v4_github_check import check,plan_check,unpack


def rotations():
    return [dict(uid='q',perm=p,turn=i,rgb_files=['a','b'],text_sha='x')
            for i,p in enumerate(([0,1],[1,0]))]


class GitOnly(unittest.TestCase):
    def test_frozen_replay(self):
        log=io.StringIO()
        with redirect_stdout(log):
            check(True)
        self.assertIn('3660 decisions',log.getvalue())

    def test_view_swap_rejected(self):
        rows=rotations()
        rows[1]['rgb_files'].reverse()
        with self.assertRaises(ValueError):
            plan_check(rows,{'q'},2)

    def test_missing_order(self):
        with self.assertRaises(ValueError):
            plan_check(rotations()[:1],{'q'},1)

    def test_duplicate(self):
        rows=rotations()
        rows[1]['perm']=[0,1]
        with self.assertRaises(ValueError):
            plan_check(rows,{'q'},2)

    def test_no_labels(self):
        rows=rotations()
        rows[1]['gold']=0
        with self.assertRaises(ValueError):
            plan_check(rows,{'q'},2)

    def test_uncompressed_digest(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'data.gz'
            f.write_bytes(gzip.compress(b'known'))
            self.assertEqual(unpack(f,sha256(b'known').hexdigest()),b'known')
            with self.assertRaises(ValueError):
                unpack(f,sha256(f.read_bytes()).hexdigest())
