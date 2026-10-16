"""Verify practical query semantics, failure safety and frozen backend parity.

Run through unittest discovery; synthetic images exercise flow without weights.
"""
import inspect
import unittest
from unittest.mock import Mock
import numpy as np
from PIL import Image
from mirrorframe.query_repair_v3 import adapt, AutomaticLocatorV3
from mirrorframe.fixed_tools import AutomaticLocator
from mirrorframe.input_variants import request

class QueryV3Tests(unittest.TestCase):
    def test_warnings_allow_ordinary_modifiers(self):
        for q in ('男子的抬起的雪鞋属于哪侧？','2号球员的拿球的手属于哪侧？','神秘服装男子的手属于哪侧？'):
            r=adapt(q);self.assertEqual(r['status'],'ok');self.assertTrue(r['warnings']);self.assertFalse(r['reasons'])
    def test_negation_never_reverses(self):
        for q in ('男子的没有拿球的手属于哪侧？','男子的未拿球拍的手属于哪侧？'):
            r=adapt(q);self.assertEqual(r['status'],'unavailable');self.assertIsNone(r['queries'])
    def test_roles_objects_and_terminal_parts(self):
        r=adapt('穿白色球衣的击球手的抬起的脚属于哪侧？');self.assertEqual(r['queries']['anchor_family'],'hip')
        r=adapt('红衣运动员的握球拍的手属于哪侧？');self.assertEqual(r['queries']['target_query'],'hand holding racket.')
    def test_bad_structure_and_conflict(self):
        for q in ('没有结构','男子的未知物属于哪侧？','左侧右侧男子的手属于哪侧？'):
            self.assertEqual(adapt(q)['status'],'unavailable')
    def test_input_isolation(self):
        self.assertEqual(list(inspect.signature(adapt).parameters),['question'])
        with self.assertRaises(TypeError):adapt({'question':'男子的手','gold':'left'})
        loc=AutomaticLocatorV3.__new__(AutomaticLocatorV3);loc.detect=Mock()
        r=loc(Image.new('RGB',(100,100)),'男子的没有拿球的手属于哪侧？')
        loc.detect.assert_not_called();self.assertEqual(r['tool_calls'],0);self.assertEqual(r['observations'],{})
    def test_backend_parity(self):
        records=[]
        for cls in (AutomaticLocator,AutomaticLocatorV3):
            loc=cls.__new__(cls);loc.detect=Mock(side_effect=[[dict(box=[10,10,90,90],score=.9,label='owner')],[dict(box=[10,10,20,20],score=.9,label='target')]])
            points=np.zeros((1,17,2));points[0,5]=[30,30];points[0,6]=[60,30];loc.pose=Mock(return_value=(points,np.ones((1,17))))
            records.append(loc(Image.new('RGB',(100,100)),'男子的手属于哪侧？'))
        for key in ('observations','selected_owner','selected_target'):self.assertEqual(records[0][key],records[1][key])
        self.assertIs(AutomaticLocatorV3.detect,AutomaticLocator.detect)
    def test_failed_tool_exact_c0(self):
        item=dict(image='a.png',question='男子的手属于其自身的左侧还是右侧？')
        self.assertEqual(request(item,'C0'),request(item,'CT',dict(status='unavailable',observations={})))

if __name__=='__main__':unittest.main()
