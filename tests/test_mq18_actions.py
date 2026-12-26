"""Exercise the MQ18 training audit with artificial actions, groups and parts.

Run python -B -m unittest discover -s tests -p 'test_mq18_actions.py' -v.
No downloaded inputs are required.
"""
from pathlib import Path
import tempfile
import unittest

from scripts import mq18_actions as mq


def example(a="cut", b="hold", objects=("knife", "box")):
    return dict(primitive_lh=a, primitive_rh=b, obj_list_lh=[objects[0]],
                obj_list_rh=[objects[1]])


class AuditTest(unittest.TestCase):
    def test_half_open_and_nested_filter(self):
        hit = ((0, 4), (3, 6))
        rows = [("q", ((0, 3), (3, 6)), example()), ("q", (None, (1, 2)), example()),
                ("q", hit, example(a=None)), ("q", hit, example(a="hold")),
                ("q", hit, example() | {"obj_list_lh": ["knife", "pan"]}),
                ("q", hit, example(objects=("cap", "body"))),
                ("q", hit, example(objects=("box", "box"))),
                ("q", hit, example(objects=("box", "box2"))), ("q", hit, example())]
        counts, raw, strict = mq.select(rows, {"cap": "jar", "body": "jar"},
                                         {"knife": "Knife", "box": "Box", "box2": "Box"})
        self.assertEqual(counts, dict(segments=9, both=8, overlap=7, different_actions=5,
                                      one_each=4, same_id=1, same_instance_different_id=1,
                                      different_instances=2, strict=1))
        self.assertEqual(len(raw), 5)
        self.assertEqual(strict, [("q", ("cut", "Knife"), ("hold", "Box"))])

    def test_root_and_cycle(self):
        self.assertEqual(mq.ancestor(1, {1: 2, 2: 3}), 3)
        with self.assertRaises(ValueError):
            mq.ancestor(1, {1: 2, 2: 1})

    def test_holdout_removes_every_duplicate(self):
        rows = [("s__X/1", "a", "b")] * 4 + [("s__X/2", "b", "a")]
        self.assertEqual(mq.majority(rows, str)["credit"], 0)
        self.assertEqual(mq.majority(rows, mq.group),
                         dict(n=10, credit=5, unseen=10, seen_ties=0))

    def test_seen_tie(self):
        rows = [("1", "a", "b"), ("2", "b", "a"), ("3", "a", "b")]
        self.assertEqual(mq.majority(rows, str), dict(n=6, credit=2, unseen=0, seen_ties=4))

    def test_single_reversal_does_not_imply_both(self):
        rows = [("s__X/q", "a", "b"), ("s__Y/q", "b", "c")]
        self.assertEqual(mq.reversals(rows, False)["disjoint"], 1)
        self.assertEqual(mq.reversals(rows, True)["disjoint"], 0)

    def test_disjoint_and_independent_group_counts(self):
        rows = [("s__X/1", "a", "b"), ("s__X/2", "b", "a"), ("s__Y/3", "b", "a")]
        self.assertEqual(mq.reversals(rows * 2, True),
                         dict(keys=1, sequences=3, edges=2, disjoint=1, same_group=1, cross_group=1))
        self.assertEqual(mq.reversals([("s__X/1", "a", "b"), ("s__X/1", "b", "a")],
                                      True)["edges"], 0)

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "program.tar").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "version"):
                mq.load(Path(folder))
