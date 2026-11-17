"""Candidate reuse must preserve actual detector identity and target kind."""
import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('human',Path(__file__).resolve().parents[1]/'scripts/annotation/prepare_full_human_tool_repairs.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class HumanToolTests(unittest.TestCase):
    def test_actual_pool_reusable_with_new_owner_description(self):
        c=dict(status='complete',image_sha256='a',record=dict(actual_tool=True,is_gold=False,kind='hand',family='shoulder'))
        q=dict(question='穿红衣人物的抬起的手属于其自身的左侧还是右侧？',image_sha256='a')
        self.assertTrue(m.can_reuse(c,q));self.assertFalse(m.can_reuse(c,dict(q,image_sha256='b')))
        self.assertFalse(m.can_reuse(c,dict(q,question='人物的脚属于其自身的左侧还是右侧？')))
    def test_review_geometry_never_reused_as_detector(self):
        c=dict(status='complete',image_sha256='a',record=dict(actual_tool=True,is_gold=True,kind='hand',family='shoulder'))
        self.assertFalse(m.can_reuse(c,dict(question='人物的手属于左侧还是右侧？',image_sha256='a')))

if __name__=='__main__':unittest.main()
