"""Regression checks for validation routing and matched crop/fallback comparisons.

Run with unittest discovery; fixtures contain synthetic letters and view geometry.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import eval_native_tool_val as tool


class NativeToolValidationTests(unittest.TestCase):
    def test_entropy_is_comparable_across_option_counts(self):
        for n in (2,4):
            self.assertAlmostEqual(tool.normalized_entropy([8]*n),1)
            self.assertLess(tool.normalized_entropy([30]+[1]*(n-1)),.25)
            self.assertAlmostEqual(tool.normalized_entropy([0]*n),tool.normalized_entropy([200]*n))

    def test_visible_evidence_included_without_hidden_target(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            item=root/'items'/'example'
            item.mkdir(parents=True)
            (item/'normalized_geometry.json').write_text(json.dumps(dict(value=dict(
                owner_box=[250,250,750,750],target_box=None,evidence_boxes=[[0,0,100,100]]))))
            crop=tool.bounds(dict(route='animal',id='example'),{},root,(100,200))
            self.assertEqual(crop,[0,0,87,173])
