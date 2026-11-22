"""Check cyclic score alignment for the native RL validation reader; run via unittest."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from native_rl_option_order import aligned
from annotation.native_official import rotated


class NativeOrderTests(unittest.TestCase):
    def test_recovers_semantic_values_at_every_shift(self):
        names=['paw','hoof','eye','ear']
        for n in (2,4):
            options=[f"{'ABCD'[i]}. {names[i]}" for i in range(n)]
            scores=dict(zip(names[:n],[3,9,1,6][:n]))
            for shift in range(n):
                shown=rotated(options,shift)
                values=[scores[s.split('. ',1)[1]] for s in shown]
                self.assertEqual(aligned(values,shift),list(scores.values()))
