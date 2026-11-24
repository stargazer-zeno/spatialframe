"""Test source-level side permutations, matched fallback, and the score-release boundary."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
controls = importlib.import_module("audit_animal_laterality_controls")


class LateralityControls(unittest.TestCase):
    def test_matched_sides_and_fixed_fallback(self):
        rows = [
            dict(source="one", parent=(-1,1), match=(1,1), truth=(1,1)),
            dict(source="two", parent=(1,1), match=(-1,1), truth=(-1,1)),
            dict(source="three", parent=(-1,-1), match=(1,-1), truth=(1,-1)),
            dict(source="four", parent=(1,1), match=(1,1), truth=(-1,-1)),
            dict(source="five", parent=(-1,1), match=None, truth=(-1,1)),
        ]
        result = controls.describe(rows)
        self.assertEqual((result["parent_correct"], result["nominal_correct"], result["swapped_correct"]), (1,4,1))
        self.assertEqual(result["strata"]["front"]["predicted_left"],2)
        self.assertEqual(result["strata"]["hind"]["predicted_right"],0)
        self.assertAlmostEqual(result["shuffle_exact_mean_correct"],3.0)
        self.assertLess(abs(result["shuffle_mean_correct"] - 3), .08)
        self.assertEqual(result["nominal_fixes"],3)
        self.assertEqual(result["nominal_harms"],0)

    def test_unchanged_when_no_side_evidence(self):
        r=dict(source="one",parent=(1,-1),match=None,truth=(1,-1))
        result=controls.describe([r])
        self.assertEqual(result["shuffle_null_95_correct"],[1.,1.])
        self.assertEqual(result["paired_bootstrap_95_pp"],[0.,0.])
        self.assertEqual(result["shuffle_one_sided_tail"],1.)
        with self.assertRaisesRegex(ValueError, "source"):
            controls.describe([r,r])

    def test_reordered_semantics_and_release_guard(self):
        opts=["A. Right hind", "B. Left posterior", "C. Right front", "D. Left foreleg"]
        self.assertEqual(controls.identities(opts),[(-1,-1),(1,-1),(-1,1),(1,1)])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"status.json").write_text(json.dumps({"stage":"collect","status":"running"}))
            with self.assertRaisesRegex(ValueError,"incomplete"):
                controls.audit(path/"missing_pilot",path,path/"missing_gold")
