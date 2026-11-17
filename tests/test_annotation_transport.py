"""Verify API transmission copies preserve originals and geometry proportions."""
import tempfile
from pathlib import Path
import unittest
from PIL import Image
from mirrorframe.annotation_transport import transport_image
from mirrorframe.io import sha256

class TransportTests(unittest.TestCase):
    def test_small_original_reused(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.png';Image.new('RGB',(100,50)).save(p)
            self.assertEqual(transport_image(p,Path(t)/'out'),(str(p),100,50))
    def test_large_copy_and_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.png';Image.new('RGB',(4000,2000),'red').save(p);h=sha256(p)
            r=transport_image(p,Path(t)/'out');self.assertEqual(r[1:],(1600,800))
            self.assertNotEqual(r[0],str(p));self.assertEqual(h,sha256(p))
            self.assertEqual(r,transport_image(p,Path(t)/'out'))
            self.assertTrue(Path(r[0]).with_suffix('.json').exists())

if __name__=='__main__':unittest.main()
