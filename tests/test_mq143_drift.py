"""Check the MQ143 post-run tie audit without consulting any data files.

Use unittest discover -s tests -p 'test_mq143*.py'.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq143_drift import gap


class LetterGap(unittest.TestCase):
    def test_width(self):
        packet={"scores":[2,2]+[999]*8+[4,5]}
        self.assertEqual(gap(packet,2),0)
        self.assertEqual(gap(packet,4),1)

    def test_historical(self):
        packet={"scores":[.125,0]+[20]*8}
        self.assertEqual(gap(packet,2),.125)
        with self.assertRaises(ValueError):
            gap(packet,4)


if __name__=="__main__":
    unittest.main()
