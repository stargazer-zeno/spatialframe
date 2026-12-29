"""Test CPU delivery guards and known paired effects on entirely invented IDs.

python -B -m unittest discover -s tests -p 'test_mq147*.py' -v
No fixture uses benchmark answers or writes simulated submissions.
"""
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq8_data import digest, dump
from mq141_requests import submissions
from mq145_pairs import ARMS, MODELS, validate
import mq147_receipt as receipt
import mq147_score as score


def fixture():
    rows, refs, labels = [], [], []
    decisions = {m: [] for m in MODELS}
    for i in range(1107):
        family = "human2" if i < 725 else "animal2" if i < 829 else "animal4"
        n = int(family[-1])
        source = str(i if i < 1099 else i-8)
        topic = "0" if i < 8 else str(1 + (int(source)-8) % 828)
        groups = dict(primary=source, near=source, wording=topic, combined=topic)
        r = dict(uid=f"fake{i}", key=f"item{i}", sha=f"picture{i}", family=family, groups=groups,
                 options=list("ABCD"[:n]), part="leg" if i < 474 else "")
        rows.append(r)
        refs.append(dict(id=r["key"], answer="ABCD"[i % n], family=family, n=n))
        labels.append(dict(route="geometry" if i < 147 else "direction" if i < 224 else "unchanged",
                           wording="seen" if i < 478 else "other"))
        for m in MODELS:
            item = {}
            for arm in ARMS:
                choice = i % n
                if (i < 8 and m == "iv" and arm == "M") or i == 830:
                    choice = (choice + 1) % n
                values = ["ABCD"[(choice-s) % n] for s in range(n)]
                if (i, m, arm) in ((8, "q4", "M"), (9, "q8", "Full")):
                    values[0] = ""
                if i == 829:
                    values[1:3] = ["", ""]
                if i == 831:
                    values[-1] = "B"
                item[arm] = dict(answers=values)
            decisions[m].append(item)
    return rows, {m: submissions(rows, d) for m, d in decisions.items()}, labels, refs[::-1]


class KnownEffects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.files, cls.labels, cls.refs = fixture()
        cls.report, cls.cases = score.calculate(cls.rows, cls.files, cls.labels, cls.refs)

    def test_primary(self):
        self.assertEqual((self.report["seed"], self.report["reps"]), (17, 10000))
        self.assertIn("| iv | 1106/1107 | M | 1098 | 8 | 0 | +8 |", score.render(self.report))
        for metric in ("original", "circular"):
            v = self.report[metric]
            c = v["by_group"]["primary"]["comparisons"]["M"]
            self.assertEqual(c["net"], [1, -1, 8])
            self.assertEqual(c["pp"], [0.0903, -0.0903, 0.7227])
            self.assertEqual(c["p"], [1, 1, 2/256])
            self.assertEqual(c["holm"], [1, 1, 6/256])
            self.assertEqual(v["full_minus_m"]["q4"]["gain_from_blank"], 1)
            self.assertEqual(v["full_minus_m"]["q8"]["harm_to_blank"], 1)
            self.assertEqual(self.cases[metric]["fake9"]["full_minus_m"]["q8"], -1)
            self.assertEqual(v["full_minus_m"]["iv"]["route"]["geometry"]["gain"], 8)

    def test_group_collapse(self):
        v = self.report["original"]
        other = v["by_group"]["combined"]
        self.assertEqual(other["units"], 829)
        self.assertEqual(other["comparisons"]["M"]["holm"], [1, 1, 1])
        leave = v["full_minus_m"]["iv"]["leave_one_out"]
        self.assertEqual((leave["primary"]["low"], leave["primary"]["erase_gain"]), (7, 0))
        self.assertEqual((leave["wording"]["low"], leave["wording"]["erase_gain"]), (0, 1))
        self.assertEqual(score.influence([1, 1, 0], ["x", "x", "y"])["low"], 0)
        self.assertEqual(score.influence([1, 1, 0], ["x", "y", "y"])["low"], 1)

    def test_circular_two_blanks_one_question(self):
        a, b = self.report["original"], self.report["circular"]
        self.assertEqual(a["official"]["iv"]["Full"]["correct"], 1106)
        self.assertEqual(b["official"]["iv"]["Full"]["correct"], 1104)
        self.assertEqual(b["shared"]["Full"]["blank_by_model"], [1, 2, 1])
        self.assertEqual(b["shared"]["Full"]["unhit"], 3)
        self.assertEqual(b["shared"]["Full"]["wrong"], 2)
        self.assertNotIn("Full", self.cases["circular"]["fake829"]["wrong"])

    def test_reject_misaligned(self):
        model = self.files["iv"]
        for k, x in (("id", "item1"), ("shift", False), ("prediction", "D")):
            record = model["M"]["circular"][0]
            with patch.dict(record, {k: x}), self.assertRaises(ValueError):
                validate(self.rows, model)

    def test_reject_blank_or_repeated_reference(self):
        for change in ({"answer": ""}, {"id": self.refs[1]["id"]}):
            with patch.dict(self.refs[0], change), self.assertRaises(ValueError):
                score.calculate(self.rows, self.files, self.labels, self.refs, 2)


class UnknownAnswers(unittest.TestCase):
    def test_exhaustive_possible_credit(self):
        for n in (2, 4):
            for predictions in product("ABCD"[:n] + " ", repeat=n):
                entries = [dict(shift=j, prediction=x.strip()) for j, x in enumerate(predictions)]
                credit = [a for a in range(n) if all(x == "ABCD"[(a-j) % n]
                          for j, x in enumerate(predictions))]
                self.assertEqual(receipt.feasible(entries, n), credit[0] if credit else None)

    def test_one_sided_limits(self):
        def case(a, b):
            def f(s):
                seq = [dict(prediction=x.strip(), shift=i) for i, x in enumerate(s)]
                return dict(original=seq[:1], circular=seq)
            files = {"model": {"Full": f(a), "M": f(b)}}
            v = receipt.limits([dict(options=["A", "B"])], files)["circular"]["model"]
            return v["low"], v["high"]
        self.assertEqual(case("AB", "AA"), (0, 1))
        self.assertEqual(case(" B", "BA"), (-1, 0))
        self.assertEqual(case("AA", " B"), (0, 0))
        self.assertEqual(case("AB", "BA"), (-1, 1))


class DeliveryGate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "test_mq146_full_gpu"
        self.run.mkdir()

    def attempt(self, run, pin="unused"):
        new = self.root / "new"
        with patch.object(score, "reference") as read:
            with self.assertRaises((ValueError, FileNotFoundError)):
                score.main(self.root, self.root, run, self.root, pin, new)
            read.assert_not_called()
        self.assertFalse(new.exists())

    def test_reject_smoke_and_failed_jobs_before_reference(self):
        self.attempt(self.root / "test_mq146_smoke_gpu")
        self.attempt(self.run)
        (self.run / "exit").write_text("1")
        self.attempt(self.run)
        (self.run / "exit").write_text("0")
        self.attempt(self.run)

    def test_reject_receipt_mix_before_reference(self):
        path = self.root / "receipt.json"
        dump(path, dict(snapshot=dict(mode="smoke")))
        with patch.object(score, "snapshot", return_value=([], dict(mode="full"))):
            self.attempt(self.run, "0" * 64)
            self.attempt(self.run, digest(path))

    def test_reject_incomplete_and_self_resealed_files(self):
        path = self.run / "seal.json"
        f = self.run / "summary.json"
        f.write_text("original")
        dump(path, dict(files={"summary.json": digest(f)}))
        original = digest(path)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            receipt.checked_files(self.run, original, receipt.PANEL)
        f.write_text("new")
        path.write_text('{"files":{"summary.json":"' + digest(f) + '"}}')
        with self.assertRaises(ValueError):
            receipt.checked_files(self.run, original, {f.name})


if __name__ == "__main__":
    unittest.main()
