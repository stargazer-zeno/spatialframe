"""Check anatomical sign, low visibility, and option-order handling of the human RL head."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from native_human_pose_policy import answer, pose_features


class HumanPosePolicyTest(unittest.TestCase):
    def test_semantic_answer_survives_permutation_and_respects_tool_failure(self):
        points = [[2., 2.] for _ in range(17)]
        points[10] = [20., 20.]
        scores = [0.8] * 17
        tool = {'observations':{'target_box':[1, 1, 3, 3]}, 'raw_pose':{'points':points,'scores':scores}}
        view = {'reference':[0., 1.], 'used':True, 'options':['A. Left','B. Right']}
        weights = [0.,0.,3.,0.]
        self.assertEqual(answer(weights,view,{'part':'hand'},tool),'A')
        rev = dict(view, reference=[1.,0.], options=['A. Right','B. Left'])
        self.assertEqual(answer(weights,rev,{'part':'hand'},tool),'B')
        self.assertEqual(answer(weights,dict(view,used=False),{'part':'hand'},tool),'B')
        scores[9] = 0.
        self.assertEqual(pose_features(tool,'hand'),[0.,0.])
