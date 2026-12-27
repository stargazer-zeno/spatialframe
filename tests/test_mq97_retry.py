"""Offline transport regression tests for mq97_retry.

Run python -B -m unittest discover -s tests -p 'test_mq97_retry.py' -v.
All byte ranges are simulated. No external connection is made.
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq97_retry as transport


class Chunk(io.BytesIO):
    status = 206

    def __init__(self, data, header):
        super().__init__(data)
        self.headers = {"Content-Range": header}


class RangeRead(unittest.TestCase):
    def test_resume_after_partial_read(self):
        n = transport.SIZE
        chunks = [Chunk(b"a", f"bytes {n-3}-{n-1}/{n}"), TimeoutError(),
                  Chunk(b"bc", f"bytes {n-2}-{n-1}/{n}")]
        with patch("urllib.request.urlopen", side_effect=chunks) as get, patch("time.sleep"), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(transport.part(n-3), b"abc")
        ranges = [x.args[0].get_header("Range") for x in get.call_args_list]
        self.assertEqual(ranges, [f"bytes={n-3}-{n-1}", f"bytes={n-2}-{n-1}", f"bytes={n-2}-{n-1}"])

    def test_reject_misaligned_range(self):
        with patch("urllib.request.urlopen", return_value=Chunk(b"a", "bytes 0-0/1")):
            with self.assertRaisesRegex(ValueError, "wrong range"):
                transport.part(transport.SIZE-1)
