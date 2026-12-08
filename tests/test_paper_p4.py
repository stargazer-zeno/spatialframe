"""Exercise P4 memory-gate boundaries and the permitted 3090 selection.

Run via unittest discovery. Device inventory and processes are synthetic.
"""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p4_audit import headroom_pass
from paper_p4_sft import idle


class ScaleGateTest(unittest.TestCase):
    def test_headroom(self):
        boundary=1536*1024**2
        self.assertTrue(headroom_pass(boundary))
        self.assertFalse(headroom_pass(boundary-1))

    def test_reserved_devices_excluded(self):
        inventory=[('0','a'),('1','b'),('2','c'),('3','d')]
        with patch.dict(os.environ),patch('paper_p4_sft.free_gpus',return_value=(inventory,'snapshot')),patch('paper_p4_sft.subprocess.check_output',return_value='b\n'):
            self.assertEqual(idle(),('c','snapshot'))
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'c')
