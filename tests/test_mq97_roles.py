"""Offline MQ97 regression tests with synthetic inputs only.

python -B -m unittest discover -s tests -p 'test_mq97_roles.py' -v
Checks provenance gates, program semantics, role identity and rank shortcuts.
"""
from collections import Counter, defaultdict
import gzip
from itertools import combinations, product
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq97_input as data
import mq97_blind as blind
import mq97_trace as trace
import mq97_score as score
import mq97_check as check
import mq97_sense as sense
import mq97_gqa as photo
from mq94_panels import Row

ATTR = [("sphere", "small", "red", "metal"), ("cube", "large", "blue", "metal"),
        ("sphere", "large", "green", "rubber"), ("sphere", "small", "yellow", "rubber")]


def relations(order):
    return {d: [[j for j, x in enumerate(order) if (x < v if d in ("left", "front") else x > v)]
                for v in order] for d in trace.OPP}


E = relations([0, 1, 2, 3])
OPS = [("scene", [], None), ("filter_shape", [0], "cube"), ("unique", [1], None),
       ("relate", [2], "left"), ("filter_shape", [3], "sphere"), ("unique", [4], None),
       ("query_color", [5], None)]


class SourceTests(unittest.TestCase):
    def test_stream_all_boundaries(self):
        raw = json.dumps({"scenes": [{"split": "train", "x": "一"}, {"split": "train"}],
                          "info": {"split": "train"}}, ensure_ascii=False).encode()
        for step in range(1, len(raw)):
            rows = list(data.items([raw[:step], raw[step:]], "scenes"))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["x"], "一")

    def test_stream_failure(self):
        bad = [b'{"info":{"split":"train"},"scenes":[{"split":"test"}]}',
               b'{"scenes":[{"split":"train"}', b'{"scenes":[{"split":"train"} {}]}']
        for raw in bad:
            with self.assertRaises(ValueError):
                list(data.items([raw], "scenes"))

    def test_train_members(self):
        self.assertEqual(set(data.PINS), {"scenes", "questions"})
        with self.assertRaises(KeyError):
            list(data.member("val", {}))
        with self.assertRaises(ValueError):
            list(data.fetch(data.TOTAL, 1))

    def test_noncausal(self):
        with self.assertRaisesRegex(ValueError, "edge"):
            data.program(dict(program=[dict(inputs=[0])]))

    def test_blind_fingerprint(self):
        base = dict(image_index=42, question_index=3, question="LEFT?", answer="red")
        self.assertEqual(data.record(base, OPS), data.record(dict(base, answer="blue"), OPS))
        self.assertEqual(data.hashed("Left"), data.hashed("LEFT!"))
        self.assertNotEqual(data.hashed("Left"), data.hashed("Right"))

    def test_seal_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"seal.json").write_text(json.dumps(dict(protocol=data.PLAN, code=blind.code(), frame="x")))
            (root/"frame.gz").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "seal"):
                blind.verify(root)


class Semantics(unittest.TestCase):
    def test_terminal(self):
        self.assertEqual(data.steps(OPS), ([(3, 5)], 5))
        values = trace.execute(OPS, ATTR, E)
        self.assertEqual(values[-1], "red")
        self.assertEqual(trace.events(OPS, values), ([0, 1], [[0, 1, "left", [(0, "sphere")], 2]]))

    def test_local_only(self):
        ops = OPS[:-1]+[("same_color", [5], None), ("count", [6], None)]
        v = trace.execute(ops, ATTR, E)
        self.assertEqual(trace.answer(v[-1]), "0")
        self.assertIsNone(data.steps(ops)[1])
        self.assertIsNone(trace.events(ops, v)[1][0][-1])

    def test_multi_target_or_invalid(self):
        for op in (("unique", [0], None), ("new", [0], None)):
            with self.assertRaises(ValueError):
                trace.execute(OPS+[op], ATTR, E)

    def test_composition(self):
        ops = OPS+[("same_material", [5], None), ("union", [7, 3], None), ("count", [8], None),
                   ("intersect", [7, 3], None), ("exist", [10], None), ("count", [10], None),
                   ("greater_than", [9, 12], None), ("equal_integer", [9, 12], None),
                   ("less_than", [12, 9], None)]
        vals = trace.execute(ops, ATTR, E)
        self.assertEqual(vals[7:11], [{1}, {0, 1}, 2, set()])
        self.assertEqual([trace.answer(v) for v in vals[11:]], ["no", "0", "yes", "no", "yes"])

    def test_invalid_inverse(self):
        edges = relations([0, 1])
        edges["left"][1] = []
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            trace.scene(dict(objects=[dict(zip(trace.ATTRS, v)) for v in ATTR[:2]], relationships=edges))

    def test_reused_object(self):
        ev = [0, 1, "left", [(0, "sphere")], 2]
        pool, ds, diff, reasons = score.resolve(ev, [0, 1, 2], ATTR, E)
        self.assertEqual((pool, ds, diff), ({0, 2, 3}, {3}, {3}))
        self.assertEqual(reasons["used_elsewhere"], 1)

    def test_attributes_and_class(self):
        ev = [0, 1, "left", [(1, "small")], 1]
        _, ds, diff, _ = score.resolve(ev, [0, 1], ATTR, E)
        self.assertEqual(ds, {3})
        self.assertFalse(diff)

    def test_no_opposite(self):
        edges = relations([0, 1, 1, 3])
        _, ds, _, counts = score.resolve([0, 1, "left", [], None], [0, 1], ATTR, edges)
        self.assertEqual(ds, {3})
        self.assertEqual(counts["no_opposite"], 1)


class Roles(unittest.TestCase):
    def test_not_distinct_questions(self):
        rows = [("a", 0, 1, {2}), ("a", 1, 0, {2}), ("b", 2, 1, {0})]
        self.assertFalse(score.positions(rows)["TRD"])
        self.assertFalse(check.representatives({"a"}, {"a"}, {"b", "c"}))

    def test_common_unmasked(self):
        rows = [("a", 1, 0, {2}), ("b", 2, 3, {0, 1}), ("c", 0, 1, {2})]
        for f in (score.positions, check.changes):
            n = f(rows)
            self.assertGreaterEqual(n["TRD"], 1)
            # x=0 leaves (1,2) on a and b. x=1 leaves (0,2) on c and b.
            self.assertEqual(n["RD_common"], 2)
            self.assertEqual(n["TRD_common"], 2)
            self.assertLessEqual(n["RD_common"], n["RD_control"])

    def test_joint_role_needs_third_text(self):
        q = [("a", 1, 0, {2}), ("b", 2, 3, {0, 1}), ("a", 0, 1, {2})]
        for f in (score.positions, check.changes):
            self.assertTrue(f(q)["RD_common"])
            self.assertFalse(f(q)["TRD_common"])

    def test_nested(self):
        self.assertTrue(score.nested([{3, 4}, {3}, set(), {3, 4}]))
        self.assertFalse(score.nested([{1, 2}, {1, 3}]))

    def test_no_remaining_competitor(self):
        q = [("a", 1, 0, {2}), ("b", 2, 3, {0})]
        self.assertEqual(score.positions(q)["RD"], 1)
        self.assertEqual(score.positions(q)["RD_control"], 0)

    def test_switch_algorithms(self):
        cases = [(t, r, set(range(3))-{t, r}) for t, r in product(range(3), repeat=2) if t != r]
        for triple in product(cases, repeat=3):
            for ids in ("abc", "abb", "aaa"):
                q = [(k, *v) for k, v in zip(ids, triple)]
                self.assertEqual(score.positions(q), check.changes(q))

    def test_ordered_sides(self):
        for n in range(2, 7):
            edges = relations(list(range(n))[::-1])
            for d in trace.OPP:
                for length in range(1, n+1):
                    for ids in combinations(range(n), length):
                        pool = set(ids)
                        m, ts = score.feasible(pool, d, edges)
                        if m:
                            self.assertEqual(len(ts), 1)
                        for r, choices in enumerate(edges[d]):
                            if len(set(choices) & pool) == 1:
                                self.assertEqual(ts, {score.extremes(pool, r, d, edges)["extreme"]})

    def test_non_ordered_exception(self):
        edges = {"left": [[], [], [0], [1]], "right": [[2], [3], [], []]}
        self.assertEqual(score.feasible({0, 1}, "left", edges), (2, {0, 1}))

    def test_scenewise(self):
        rows = [[2, 4, "x", [0, 1], [[0, 1, "left", [], 2]]]]
        p = defaultdict(score.Panel)
        n, u, c = defaultdict(Counter), defaultdict(Counter), Counter()
        score.audit(rows, (ATTR, E), set(), p, n, u, c)
        self.assertEqual(p["main"].finish()["macro"]["extreme_answer"], 1)
        self.assertEqual(c["local"], 1)
        self.assertFalse(any(k.endswith("_answer") for k in p["local"].totals))
        self.assertEqual(n["main"]["TR_images"], 0)
        self.assertEqual(check.recount(rows, ATTR, E, set())[1]["main"]["second_D"], 1)


class Photos(unittest.TestCase):
    def test_positions_are_not_semantic_roles(self):
        a = Row("a", "b", "choose", "X", 5, 1, "first", "", "")
        b = a._replace(forward=0, text="second")
        obj = {"a": [1, 1, 1, 0], "b": [1, 2, 1, 1]}
        n = photo.summarize([a, b], obj)
        self.assertEqual(n["two_positions_objects"], 2)
        self.assertEqual(n["switch_and_repeat_objects"], 1)
        self.assertEqual(photo.summarize([a, b._replace(text="first")], obj)["two_positions_objects"], 0)

    def test_iou(self):
        self.assertEqual(sense.iou([2, 4, 0, 5], [2, 4, 1, 6]), 2/3)
        self.assertEqual(sense.iou([2, 2, 0, 0], [2, 2, 0, 0]), 0)

    def test_spatial_polarity(self):
        def ann(x, v):
            return dict(predicate="above", subject=dict(name="Cat", bbox=[0, 1, x, x+1]),
                        object=dict(name="tree", bbox=[3, 4, 3, 4]), label=v)
        items = [ann(1, True), ann(6, False)]
        counts = sense.audit([dict(split="test"), dict(split="train", url="a", annotations=items)])
        self.assertEqual(sum(c.get("distinct_opposite_pairs", 0) for c in counts.values()), 1)
        items[1]["label"] = True
        self.assertEqual(len(list(sense.pairs(items))), 4)
