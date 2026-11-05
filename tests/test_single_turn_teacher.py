"""Check public-only decisions, matched availability and strict call supervision.

Run with unittest; synthetic histories and predictions require no model/GPU.
"""
import unittest
from mirrorframe.single_turn_teacher import decision_history, opportunities
from mirrorframe.relational_tool_probe import history


class SingleTurnTeacherTests(unittest.TestCase):
    def test_public_whitelist(self):
        item=dict(image='/public/image.png',question='身体哪侧？',semantic_answer='SECRET',pair_id='PRIVATE')
        h=decision_history(item)
        self.assertNotIn('SECRET',str(h));self.assertNotIn('PRIVATE',str(h))
        self.assertIn('locate',h[0]['content'][1]['text'])
        self.assertEqual(len(h),1)

    def test_unique_visual_correction(self):
        self.assertTrue(opportunities('left','right','left','right','ok')['call'])
        self.assertFalse(opportunities('left','right','right','right','ok')['call'])
        self.assertFalse(opportunities(None,'right','left','right','ok')['call'])
        self.assertFalse(opportunities('left','right','left','right','unavailable')['call'])
        self.assertFalse(opportunities('unknown','right','left','right','ok')['call'])

    def test_both_correct_direct_and_wrong_mask(self):
        self.assertTrue(opportunities('left','left','left','left','ok')['active'])
        self.assertFalse(opportunities('left','left','left','right','ok')['active'])

    def test_matching_tool_control(self):
        item=dict(image='original.png',question='当前问题')
        t=history(item,'V3','v3.png','ok');o=history(item,'V3','copy.png','ok')
        self.assertEqual(t[0]['content'][-1],o[0]['content'][-1])
        t[0]['content'][1]['image']='copy.png';self.assertEqual(t,o)
        self.assertEqual(len(history(item,'V3',None,'unavailable')[0]['content']),2)
        with self.assertRaises(ValueError):history(item,'V3','invented.png','unavailable')
