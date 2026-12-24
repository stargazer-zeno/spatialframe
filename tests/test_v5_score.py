"""Exercise v5_score with temporary synthetic JSONL and verify report statistics.

Usage: python -B -m unittest discover -s tests -p 'test_v5_score.py' -v
All fixtures and output reports are ephemeral. No images, weights or GPU required.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from scripts import v5_score


Y = [[1, 1, 1, 0], [1, 0, 0, 0]]
BACKWARDS = [[1-x for x in axis] for axis in Y]


def scene(uid, group):
    return {"id": uid, "group": group, "roles": ["red", "blue", "green"],
            "d": [[.8, .6], [-.8, .6]], "f": [[0, 1], [1, 0]], "y": Y}


def pred(uid, matrix=Y):
    return {"id": uid, "pred": matrix}


class TestScore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gold = self.write("g", [scene("a", "g1"), scene("b", "g2")])
        self.good = self.write("ok", [pred("b"), pred("a")])
        self.bad = self.write("bad", [pred("a", BACKWARDS), pred("b", BACKWARDS)])

    def write(self, name, rows):
        path = self.root / (name + ".jsonl")
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        return path

    def test_diagnostic_geometry(self):
        c = v5_score.controls([scene("a", "g")])
        self.assertEqual(c["oracle_camera"][0].tolist(), [[1]*4, [1, 1, 0, 0]])
        self.assertEqual(c["oracle_self"][0].tolist(), [[1, 1, 0, 0], [1, 1, 0, 0]])

    def test_cli_paired_statistics_and_immutable_outputs(self):
        out = self.root / "audit"
        args = ["--gold", str(self.gold), "--pred", "base="+str(self.bad),
                "--pred", "model="+str(self.good), "--out", str(out)]
        v5_score.main(args)
        ElementTree.parse(out / "summary.svg")
        self.assertIn("净纠错", (out / "README.md").read_text(encoding="utf-8"))
        result = json.loads((out / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(result["reference"], "base")
        m = result["metrics"]
        self.assertEqual(m["axis_four"]["n"], 4)
        self.assertEqual(m["axis_four"]["valid_draws"], 10000)
        s = m["axis_four"]["scores"]["model"]
        self.assertEqual((s["net"], s["only_reference"], s["ci95_pp"]), (4, 0, [100., 100.]))
        self.assertEqual(m["question"]["scores"]["model"]["net"], 16)
        self.assertEqual(m["both_axes_fail"]["scores"]["model"]["net"], -2)
        self.assertEqual(m["scene_eight"]["scores"]["model"]["count"], 2)
        for kind in ("change", "keep"):
            prefix = f"all_both_{kind}_both_"
            self.assertEqual(m[prefix+"correct"]["n"], 8)
            self.assertEqual(m[prefix+"correct"]["scores"]["model"]["count"], 8)
            self.assertEqual(m[prefix+"wrong_valid"]["scores"]["base"]["count"], 8)
            self.assertEqual(m[f"front_heading_{kind}_both_correct"]["n"], 2)
            self.assertEqual(m[f"right_position_{kind}_both_correct"]["n"], 2)
            self.assertEqual(m[f"all_diagonal_{kind}_both_correct"]["n"], 4)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            v5_score.main(args)

    def test_missing_rows_and_null_never_disappear(self):
        partial = self.write("p", [pred("a", [Y[0], [None]*4])])
        report = v5_score.score(self.gold, [f"m={partial}"], bootstrap=50)
        self.assertEqual(report["predictions"]["m"]["missing_rows"], 1)
        m = report["metrics"]
        for key, count, n in (("question", 4, 16), ("coverage", 4, 16), ("axis_four", 1, 4),
                              ("both_axes_fail", 1, 2), ("all_both_keep_both_fail", 6, 8),
                              ("all_both_keep_both_wrong_valid", 0, 8)):
            self.assertEqual((m[key]["scores"]["m"]["count"], m[key]["n"]), (count, n))

    def test_resample_groups_preserve_unequal_sizes(self):
        # One large group gained 6 units, one small group lost 2.
        gold = self.write("many", [scene(i, i // 3) for i in range(4)])
        ref = self.write("r", [pred(i, BACKWARDS if i < 3 else Y) for i in range(4)])
        alt = self.write("s", [pred(i, Y if i < 3 else BACKWARDS) for i in range(4)])
        specs = [f"r={ref}", f"s={alt}"]
        report = v5_score.score(gold, specs, seed=42, bootstrap=512)
        self.assertEqual(report, v5_score.score(gold, specs, seed=42, bootstrap=512))
        m = report["metrics"]["axis_four"]
        self.assertEqual(m["groups"], 2)
        s = m["scores"]["s"]
        self.assertEqual((s["only_method"], s["only_reference"], s["net"]), (6, 2, 4))
        self.assertEqual(s["delta_pp"], 50.)
        self.assertEqual(s["ci95_pp"], [-100., 100.])

    def test_no_spurious_ci_for_one_group_or_empty_slice(self):
        # Identical headings and displacements give no change edges.
        row = dict(scene("a", 1), f=[[0, 1]]*2, d=[[.8, .6]]*2, y=[[1]*4]*2)
        gold = self.write("one", [row])
        empty = self.write("empty", [])
        m = v5_score.score(gold, [f"m={empty}"], bootstrap=25)["metrics"]
        self.assertIsNone(m["axis_four"]["scores"]["constant_1"]["ci95_pp"])
        self.assertIsNone(m["all_both_change_both_correct"]["scores"]["m"]["rate"])
        self.assertEqual(m["all_both_keep_both_correct"]["n"], 8)

    def test_invalid_input(self):
        cases = [
            [pred("alien")], [pred("a"), pred("a")], [pred("a", [[0]*4])],
            [pred("a", [[0]*3, [0]*4])], [pred("a", [[2]*4]*2)], [pred("a", [[True]*4]*2)],
        ]
        for values in cases:
            with self.subTest(values=values), self.assertRaises(ValueError):
                path = self.write("invalid", values)
                v5_score.score(self.gold, [f"a={path}"], bootstrap=5)
        for specs in ([f"m={self.good}"]*2, [f"oracle_self={self.good}"], ["no_equal"]):
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                v5_score.score(self.gold, specs, bootstrap=5)
        for rows in ([], [scene("a", 1)]*2, [dict(scene("a", 1), y=[[None]*4]*2)],
                     [dict(scene("a", 1), d=[[0, 0]]*2)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                v5_score.score(self.write("invalidgold", rows), [f"a={self.good}"], bootstrap=5)


if __name__ == "__main__":
    unittest.main()
