"""Check MQ98 trajectory reconstruction on small examples without files.

Run python -B -m unittest discover -s tests -p 'test_mq98_audit.py'.
"""
from itertools import combinations_with_replacement
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq98_audit import changes, NAMES, paths, rowindex
from mq98_policy import ROWS


class TraceAudit(unittest.TestCase):
    def test_change_vs_benefit(self):
        shift = changes(((1,), 0), ((2,), 0), 0)
        self.assertTrue(shift["any"] and shift["first"] and shift["path"])
        self.assertFalse(shift["better"] or shift["worse"] or shift["prediction"])
        later = changes(((1, 2), 3), ((1, 4), 1), 3)
        self.assertTrue(later["path"] and later["better"] and later["prediction"])
        self.assertFalse(later["first"])
        self.assertTrue(changes(((1,), 0), ((), 0), 0)["worse"])

    def test_check_indices(self):
        for api in ("id", "side"):
            for mode in NAMES:
                self.assertEqual(ROWS[rowindex(api, mode)], ("fit", api, 1, mode))

    def test_one_question(self):
        ks = (0, 0, 2, 4)
        results = paths("exist", "side", ks, (0, 0, 1, 1), (1,)*4, "optimal")
        self.assertEqual([results[i] for i in range(4)], [((1,), 0)]*2+[((1,), 1)]*2)
        same = paths("count", "id", (3, 3), (3, 3), (8, 1), "optimal")
        self.assertEqual(same, {0: ((), 3), 1: ((), 3)})

    def test_tie_policy(self):
        ks = (0, 1, 2, 3)
        for mode, right in (("greedy", 3), ("greedy_balanced", 4), ("optimal", 4)):
            outcomes = paths("count", "side", ks, ks, (1,)*4, mode)
            self.assertEqual(sum(i == g for i, (_, g) in outcomes.items()), right)

    def test_small_partitions(self):
        for ks in combinations_with_replacement(range(4), 4):
            for task in ("exist", "count"):
                ys = ks if task == "count" else tuple(int(k > 0) for k in ks)
                for api in ("side", "id"):
                    for name in NAMES:
                        results = paths(task, api, ks, ys, (33, 2, 1, 1), name)
                        self.assertEqual(set(results), set(range(4)))
                        self.assertTrue(all(len(p) <= 2 and g in ys for p, g in results.values()))


if __name__ == "__main__":
    unittest.main()
