"""Synthetic tests for GQA training-source handling and group counts.

python -B -m unittest discover -s tests -p 'test_mq94*.py' -v
No network, model weights or GQA files are used by these tests.
"""
from collections import Counter
from pathlib import Path
import json
import sqlite3
import sys
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq94_stream import inflate, records, member
from mq94_graph import project as boxes
from mq94_project import pointers, project, operation, lexical, box_flags
from mq94_panels import Row, summarize, crossed, held, power, panel, PANELS
from mq94_check import CREATE, check_panel, check_anchor, COHORTS


def group(op, template=None, mode="verify", b="b", **kw):
    r = Row("a", b, mode, op, 31, 1, "text"+op, template or "t"+op, op)
    return r._replace(**kw)


def image(split, start=0):
    return next(str(i) for i in range(start, start+100) if held(str(i)) == split)


def graph():
    return [1000, 1000, {"a": [480, 470, 1, 1], "b": [120, 110, 1, 1], "c": [900, 920, 1, 1]}]


def relation(s="to the left of", name="verify rel"):
    return [{"operation": "select", "dependencies": [], "argument": "foo (1)"},
            {"operation": name, "dependencies": [0], "argument": "bar,"+s+",s (2)"}]


class Reading(unittest.TestCase):
    def test_streaming(self):
        raw = json.dumps({"01": {"a": ["车", "},", {"n": "x"}]}, "n09": {"k": 1}},
                         ensure_ascii=False).encode()
        for size in [1, 2, 5, 13, len(raw)]:
            self.assertEqual(dict(records(raw[i:i+size] for i in range(0, len(raw), size))),
                             json.loads(raw))

    def test_truncated(self):
        for raw in (b'{"1": {"v":1}', b'{"a": 0}', b'{"1": {}} extra'):
            with self.assertRaises(ValueError):
                list(records([raw]))

    def test_invalid_members(self):
        for i in (-1, 11, "val", True):
            with self.assertRaises(ValueError):
                list(member(i, {}))

    def test_integrity(self):
        plain = b"hi"*400
        v = zlib.compress(plain)[2:-4]
        meta = {}
        self.assertEqual(b"".join(inflate([v[:4], v[4:]], len(plain), zlib.crc32(plain), meta)), plain)
        self.assertEqual(meta["raw_bytes"], 800)
        for chunk, size, crc in [(v[:-1], 800, zlib.crc32(plain)), (v, 800, 0), (v, 700, 0)]:
            with self.assertRaises(ValueError):
                list(inflate([chunk], size, crc, {}))

    def test_scene(self):
        o = {"name": "Hat", "x": 3, "y": 4, "w": 10, "h": 8}
        m = boxes({"width": 20, "height": 20, "objects": {"a": o, "b": dict(o, name="hat", x=11)}})
        self.assertEqual(m[2], {"a": [16, 16, 1, 0], "b": [32, 16, 0, 0]})

    def test_centers(self):
        a = [100, 100, 1, 1]
        self.assertEqual(box_flags(1000, 1000, a, [135, 135, 1, 1]), 31)
        self.assertEqual(box_flags(1000, 1000, [135, 135, 1, 1], a), 31)
        self.assertEqual(box_flags(1000, 1000, a, [134, 65, 1, 0]), 9)


class Audit(unittest.TestCase):
    def test_mask(self):
        self.assertEqual(pointers({"5": "b", "1:3": "a"}, "is red hat above a lamp?"),
                         ("a", "b", "is obj above a obj"))

    def test_invalid_pointers(self):
        for a in ({"0": "a"}, {"1": "a", "0": "a"}, {"1": "-", "0": "a"}, {"0:2": "b", "1": "a"},
                  {"0:0": "a", "1": "b"}, {"2": "a", "0": "b"}, {"-1": "b", "1": "c"}):
            self.assertIsNone(pointers(a, "two words"))

    def test_no_result_dependence(self):
        q = dict(imageId="im", question="Is a above b?", annotations={"question": {"1": "a", "3": "b"}},
                 semantic=relation("above"))
        x = project(q, {"im": graph()}, Counter())
        self.assertEqual(x[4], "Y")
        q.update(answer="a", fullAnswer="z", isBalanced=True, groups={}, semanticStr="bad", entailed=["b"])
        q["annotations"].update(answer={"1": "c"})
        q["semantic"][1]["argument"] = "another,above,o (-)"
        self.assertEqual(x, project(q, {"im": graph()}, Counter()))

    def test_ambiguous(self):
        self.assertEqual(operation(relation("above|below", "choose rel")), ("choose", "Y"))
        self.assertEqual(operation(relation("below|above", "choose rel")), ("choose", "Y"))
        self.assertEqual(operation(relation("above|behind", "choose rel")), ("choose", "?"))
        self.assertEqual(operation(relation("on")), ("verify", "?"))
        self.assertEqual(operation(relation("behind")), ("verify", "Z"))

    def test_chain(self):
        p = relation()
        p[1]["dependencies"] = [1]
        self.assertIsNone(operation(p))
        self.assertIsNone(operation(relation()+relation()))

    def test_attribute(self):
        p = relation()[:1]*2+[dict(operation="different color", dependencies=[0, 1])]
        self.assertEqual(operation(p), ("attribute", "color"))
        p[-1]["operation"] = "choose older"
        self.assertEqual(operation(p), ("compare", "older"))

    def test_rule(self):
        self.assertEqual([lexical(s) for s in ("right?", "Above!", "in front of", "bright", "below left")],
                         list("XYZHX"))

    def test_missing(self):
        q = dict(imageId="unknown", semantic=relation(), question="a b",
                 annotations={"question": {"0": "a", "1": "b"}})
        counts = Counter()
        self.assertIsNone(project(q, {}, counts))
        self.assertEqual((counts["unmapped_pair"], counts["raw_verify"], counts["grounded"]), (1, 1, 0))


class Grouping(unittest.TestCase):
    def test_no_mixed_format_or_same_axis(self):
        rows = [group("Y", mode="choose"), group("X"), group("X", forward=0), group("Y", b="c")]
        p = panel({image(True): rows}, ("XY",))["hold"]
        self.assertEqual(p["pairs"], 0)
        self.assertIsNone(p["rule_macro"])

    def test_split_unseen(self):
        x = [group("X"), group("Y")]
        y = [group("X", "new"), group("Y", "fresh", forward=0)]
        t = panel({image(False): x, image(True): y}, PANELS["XY"])["hold"]
        self.assertEqual((t["images_both_new"], t["images_raw_seen"], t["same_order"]), (1, 1, 0))
        self.assertEqual(t["template_macro"], 0.)

    def test_macro(self):
        values = {image(True): [group("X")]*3+[group("Y")],
                  image(True, 120): [group("Y", rule="H"), group("X")]}
        t = panel(values, ("XY",))["hold"]
        self.assertEqual((t["rule_macro"], t["pairs"], t["rule"]), (.5, 4, 3))

    def test_anchor(self):
        rows = [group(op, b=b) for b in "bc" for op in "XY"]
        c = crossed(rows, graph(), {"tX"})
        self.assertEqual((c["strict_four"], c["bracket_X"], c["bracket_Y"]), (1, 1, 1))
        self.assertEqual((c["new_strict_X"], c["new_strict_Y"]), (0, 1))

    def test_fixed_slot(self):
        rows = [group(op, b=b, forward=int(op == "X")) for b in "bc" for op in "XY"]
        c = crossed(rows, graph(), set())
        self.assertEqual((c["shared_X"], c["shared_Y"], c["four"]), (1, 1, 0))

    def test_whole_image(self):
        g = graph()
        g[2]["a"][3] = 0
        c = crossed([group("X"), group("X", b="c")], g, set())
        self.assertEqual((c["shared_X"], c["strict_X"]), (1, 0))

    def test_power(self):
        self.assertTrue(620 <= power() <= 630)
        self.assertLess(power(discord=.1), power())

    def test_sql(self):
        data = {image(True): [group(op, b=b) for b in "bc" for op in "XYHZ"],
                image(False): [group("X"), group("Y", rule="Z")]}
        result = summarize(data, {im: graph() for im in data})
        self.assertFalse(result["projected_only"])
        db = sqlite3.connect(":memory:")
        db.execute(CREATE)
        for im, rows in data.items():
            for r in rows:
                u = 1 if r.b == "b" else -1
                db.execute("INSERT INTO q VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (im, r.a, r.b, r.mode, r.family, r.forward, r.template, r.rule, 1, 1, held(im), u, u))
        for name, expr in COHORTS.items():
            check_panel(db, result["panels"][name], expr)
        check_anchor(db, result["extra"])
        db.close()
