"""Run unittest discover -s tests -p 'test_mq73_external.py' to audit HAKE proxies."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq73_external import paired, records, tools


class External(unittest.TestCase):
    def test_occlusion_and_orientation(self):
        p = np.zeros((17, 3))
        p[7:11] = [(5, 40, 2), (10, 55, 2), (5, 24, 2), (15, 10, 2)]
        self.assertEqual(tools("raise", p, (80, 80)), (14., -15.))
        p[9, 2] = 1
        self.assertEqual(tools("raise", p, (80, 80)), (None, -15.))
        p[15:17] = [(30, 70, 2), (30, 30, 2)]
        self.assertEqual(tools("kick", p, (80, 80), [28, 68, 32, 72]), (-40., 40.))

    def test_person_dedup_and_conflict(self):
        p = dict(person=1, box=(1, 1, 60, 60), size=(80, 80), pts=np.zeros((17, 3)))
        def row(part, x=8):
            return dict(hoi_id=496, width=80, height=80, human_bbox=p["box"],
                        object_bbox=[x, 12, 30, 40], action_labels=[dict(human_part=part, partstate=7)])
        def run(*rows):
            return list(records("kick", rows, [p], Counter()))
        [person] = run(row(0), row(0))
        self.assertEqual(person["side"], 1)
        self.assertEqual(run(row(0), row(3)), [])
        self.assertEqual(run(row(0), row(0, 10)), [])
        self.assertEqual(run(row(1)), [])

    def test_empty_or_tied_support(self):
        self.assertIsNone(paired([])["ci"])
        a = dict(sha="x", side=1, main=0., control=1.)
        b = dict(sha="x", side=-1, main=-1., control=None)
        stats = paired([a, b])
        self.assertEqual(stats["main_available"], dict(n=2, hits=1, ties=1))
        self.assertEqual((stats["n"], stats["tie_any"], stats["harm"]), (1, 1, 1))
        self.assertEqual(stats["ci"], [-100., -100.])
