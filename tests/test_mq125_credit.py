"""Check the action interface, unit construction and exact-cost MQ125 optimization."""
import sys
import unittest
from pathlib import Path
from itertools import product
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq125_inputs import cap
from mq125_returns import request, action, bits, SIZE
from mq125_opt import pair, table, endpoint, KEYS
from mq125_score import units_for, RAW, combine
from mq125_audit import attainable, bounds, breakdown
from tempfile import TemporaryDirectory


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(rank=1, ask=True, cap=False, B=-1)
        self.row = dict(sha="frame", plans={"F": self.plan}, boxes=[[0]*4, [1, 1, 4, 4]],
                        regions=dict(local=[]))

    def test_cap_ties_and_gaps(self):
        rows = [dict(ask=x is not None, margin=x) for x in (.4, None, .1, .4)]
        self.assertEqual(cap(rows, 2), [True, False, True, False])
        self.assertEqual(cap(rows, 8), [True, False, True, True])
        self.assertFalse(any(cap(rows, 0)))
        with self.assertRaises(ValueError):
            cap(rows, -1)

    def test_only_requested_exact_frame_box_charged(self):
        read = Mock()
        for arm in "BC":
            self.assertEqual(action(self.row, "F", arm, read), (0, -1))
        read.assert_not_called()
        self.assertEqual(action(self.row, "F", "T", read), (1, 0))
        read.assert_called_once_with(("frame", (1, 1, 4, 4)))
        self.plan.update(ask=False, cap=True)
        with self.assertRaises(ValueError):
            request(self.row, "F", "C")
        self.assertIsNone(request(self.row, "F", "T"))
        self.plan.update(rank=None)
        self.assertIsNone(request(self.row, "F", "S"))

    def test_read_record_at_offset(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"packed"
            p.write_bytes(b"A"*SIZE+b"B"*SIZE+b"C")
            self.assertEqual(bits((p, 1)), b"B"*SIZE)
            with self.assertRaises(ValueError):
                bits((p, 2))

    def test_slot_and_price_filter_each_frame(self):
        anchor = (0, 1, 0, 0, 1)
        row = dict.fromkeys((*RAW, "PT"), anchor)
        row.update(FB=(0, 0, 0, 1, -1), PS=(1, 1, 1, 1, 1))
        other = dict.fromkeys((*RAW, "PT"), (1, 1, 1, 1, -1))
        other.update(PB=(0, 1, 1, 1, -1))
        data = {0: row, 1: other}
        self.assertIn((1, 1, 1), units_for((0, 1), data))
        self.assertEqual(units_for((0, 1), data, same_slot=True), {(1, 1, 0)})
        row.update(NB=(0, 1, 1, 1, 1))
        self.assertIn((1, 1, 1), units_for((0, 1), data, same_slot=True))
        self.assertEqual(combine([anchor, other["PT"]]), (1, 1, 0, 0))

    def test_breakdown_disjoint(self):
        rows = {}
        for i, key in enumerate(["PS", "FB", "FS", None]):
            row = dict.fromkeys(("PT", "PB", "PS"), (0, 0, 0, 0))
            if key:
                row[key] = (int(key[1] == "S"), 1, 1, 1)
            rows[i] = row
        self.assertEqual(breakdown(rows)["hand_miss"],
                         dict(unreachable=1, same_box_only=1, same_fee_only=1,
                              both_changes=1, either=0))


class BudgetTests(unittest.TestCase):
    def test_cartesian_pair(self):
        self.assertEqual(pair({(0, 0, 0), (1, 1, 1)}, {(0, 1, 0), (1, 1, 1)}),
                         {(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 1)})

    def test_not_all_exact_costs_exist(self):
        u = [{(0, 0, 0), (2, 1, 1)}]
        self.assertEqual(attainable([{0, 2}, {0, 2}]), 21)
        with self.assertRaises(ValueError):
            endpoint(table(u), 1, True)
        with self.assertRaises(ValueError):
            bounds(u, 1)
        self.assertEqual(bounds(u, 2)[1], [2, 2])

    def test_dp_against_exhaustive(self):
        cases = [[{(0, 0, 0)}, {(0, 1, 1)}, {(0, 1, 0), (0, 1, 1), (1, 0, 0)}],
                 [{(0, 0, 0), (2, 1, 1)}, {(0, 0, 0), (1, 1, 0)}, {(0, 0, 0), (1, 1, 0)}],
                 [{(0, 1, 1), (1, 1, 0)}, {(0, 1, 0), (1, 1, 1), (2, 1, 1)}]]
        for u in cases:
            dp = table(u)
            counts = [tuple(map(sum, zip(*p, strict=True))) for p in product(*u)]
            for limit in sorted({x[0] for x in counts}):
                for exact in (False, True):
                    candidates = [x for x in counts if x[0] == limit or (not exact and x[0] < limit)]
                    got = endpoint(dp, limit, exact)
                    for key, f in zip(KEYS, (lambda x: (x[1], -x[2], -x[0]),
                                             lambda x: (x[1], x[2], -x[0]),
                                             lambda x: (x[2], x[1], -x[0])), strict=True):
                        c, h, j = max(candidates, key=f)
                        self.assertEqual(got["witnesses"][key], dict(cost=c, hand=h, joint=j))


if __name__ == "__main__":
    unittest.main()
