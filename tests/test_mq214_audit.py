"""Guard pixel equality, missing evidence, and empty populations in the MQ214 audit."""
import unittest
from io import BytesIO
from PIL import Image
from mq214_audit import pixels, exhaustive, verify
from mq214_coverage import coverage
from test_mq214 import row


def encode(size, fmt):
    data = BytesIO()
    Image.new("RGB",size,(36,59,200)).save(data,fmt)
    return data.getvalue()


class Audit(unittest.TestCase):
    def test_same_pixels_different_bytes(self):
        a,b = (encode((4,3),k) for k in ("BMP","PNG"))
        self.assertNotEqual(a,b)
        self.assertEqual(pixels(a),pixels(b))

    def test_size_matters(self):
        self.assertNotEqual(pixels(encode((4,3),"PNG"))[0],
                            pixels(encode((3,4),"PNG"))[0])

    def test_duplicate_uid(self):
        with self.assertRaises(ValueError):
            coverage([row("a","x"),row("a","y")])

    def test_missing_pixel(self):
        with self.assertRaises(ValueError):
            coverage([row("a","")])

    def test_exhaustive(self):
        rows = [row(str(i),src) for i,src in enumerate("aaaabbbcd")]
        self.assertEqual(exhaustive(rows,"pixel")["pairs"],9)
        self.assertEqual(exhaustive(rows,"pixel"),coverage(rows)["human_groups"]["pixel"])

    def test_null_is_not_zero(self):
        rows = [row("a","x"),row("b","y")]
        result = coverage(rows)
        self.assertEqual(verify(rows,result)["mismatches"],0)
        result["full_minus_m"] = 0
        with self.assertRaises(ValueError):
            verify(rows,result)

    def test_repeated_image_requires_review(self):
        rows = [row("a","x"),row("b","x",question="another")]
        with self.assertRaises(ValueError):
            verify(rows,coverage(rows))
