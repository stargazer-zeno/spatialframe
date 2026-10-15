"""CPU contracts for opt-in query repair, frozen backend and review provenance.

Run via unittest discovery; synthetic images/proposals test isolation and flow,
not localization quality. Frozen review hashes check assistant provenance.
"""
import hashlib
import inspect
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image
from mirrorframe.fixed_tools import AutomaticLocator, queries
from mirrorframe.query_repair_v2 import adapt, AutomaticLocatorV2


class QueryRepairTests(unittest.TestCase):
    def test_negation_never_executes_positive_query(self):
        for prefix in ('没有拿','未拿','不拿','没拿'):
            q=adapt('男子的'+prefix+'球的手属于其自身的左侧还是右侧？')
            self.assertEqual(q['status'],'unavailable')
            self.assertIn('unsupported_negation',q['reasons'])
            self.assertIsNone(q['queries'])
        self.assertEqual(adapt('男子的拿球的手属于哪侧？')['queries']['target_query'],'hand holding ball.')

    def test_longest_object(self):
        for word,en in [('球拍','racket'),('网球拍','tennis racket'),('乒乓球拍','table tennis paddle'),('球','ball')]:
            q=adapt('红衣运动员的握'+word+'的手属于哪侧？')
            self.assertEqual(q['status'],'ok',q)
            self.assertEqual(q['queries']['target_query'],'hand holding '+en+'.')

    def test_modifiers_and_actions(self):
        q=adapt('前景戴眼镜的蓝色短袖女子的举起并握球拍的手属于哪侧？')
        self.assertEqual(q['status'],'ok',q)
        for t in ('woman','wearing blue shirt','wearing glasses','foreground'):
            self.assertIn(t,q['queries']['owner_query'])
        self.assertIn('raised',q['queries']['target_query'])
        self.assertIn('reaching toward frisbee',adapt('红衣接飞盘者的伸向飞盘的手属于哪侧？')['queries']['target_query'])

    def test_fail_closed(self):
        for question in ('2号球员的拿球的手属于哪侧？','男子的靠近板头的脚属于哪侧？',
                         '红衣男子的接触球的手属于哪侧？','神秘服装男子的手属于哪侧？',
                         '男子的握未知物的手属于哪侧？','男子的脚中心位于哪侧？'):
            q=adapt(question)
            if '未知' in question or '靠近' in question or '2号' in question or '神秘' in question or '接触' in question:
                self.assertEqual(q['status'],'unavailable',q)
                self.assertIsNone(q['queries'])

    def test_terminal_part_and_batter(self):
        q=adapt('穿白色球衣的击球手的抬起的脚属于哪侧？')
        self.assertEqual(q['status'],'ok',q)
        self.assertEqual(q['queries']['target_query'],'foot raised.')
        self.assertEqual(q['queries']['anchor_family'],'hip')
        q=adapt('运动员的抬起靠近支撑腿的脚属于哪侧？')
        self.assertEqual(q['draft']['anchor_family'],'hip')
        self.assertEqual(q['status'],'unavailable')

    def test_input_isolation(self):
        self.assertEqual(list(inspect.signature(adapt).parameters),['question'])
        self.assertEqual(list(inspect.signature(AutomaticLocatorV2.__call__).parameters),['self','image','question'])
        with self.assertRaises(TypeError):adapt({'question':'男子的手','gold':'left'})
        with self.assertRaises(TypeError):adapt('男子的手',gold='left')
        im=Image.new('RGB',(100,100));im.filename='gold_left_body_001'
        locator=AutomaticLocatorV2.__new__(AutomaticLocatorV2)
        locator.detect=Mock(side_effect=AssertionError('must not call backend'))
        r=locator(im,'男子的没有拿球的手属于哪侧？')
        self.assertEqual(r['status'],'unavailable');self.assertEqual(r['tool_calls'],0)
        self.assertEqual(r['observations'],{});locator.detect.assert_not_called()

    def test_frozen_legacy(self):
        self.assertEqual(hashlib.sha256(Path('src/mirrorframe/fixed_tools.py').read_bytes()).hexdigest(),
                         'd7edbdd83bca71f83e72389bff8306c8df55c3f88b0e82af5884e3a3eb273261')
        self.assertEqual(queries('男子的没有拿球的手属于哪侧？')['target_query'],'hand holding a ball.')
        self.assertIs(AutomaticLocatorV2.detect,AutomaticLocator.detect)
        self.assertIs(AutomaticLocatorV2.__init__,AutomaticLocator.__init__)

    def test_identical_backend_flow(self):
        records=[]
        for cls in (AutomaticLocator,AutomaticLocatorV2):
            loc=cls.__new__(cls)
            loc.detect=Mock(side_effect=[[dict(box=[10,10,90,90],score=.9,label='owner')],
                                         [dict(box=[10,10,20,20],score=.9,label='target')]])
            points=np.zeros((1,17,2));points[0,5]=[30,30];points[0,6]=[60,30]
            loc.pose=Mock(return_value=(points,np.ones((1,17))))
            r=loc(Image.new('RGB',(100,100)),'男子的手属于哪侧？')
            self.assertEqual(r['status'],'ok');self.assertEqual(r['tool_calls'],3)
            records.append(r)
        for k in ('observations','selected_owner','selected_target'):
            self.assertEqual(records[0][k],records[1][k])
        self.assertEqual(records[0]['calls'][1]['crop_box'],records[1]['calls'][1]['crop_box'])

    def test_review_is_assistant_and_frozen(self):
        root=Path('artifacts/query_repair_v2');p=root/'first_pass.json'
        freeze=json.loads((root/'first_pass_freeze.json').read_text())
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),freeze['sha256'])
        rows=json.loads(p.read_text());self.assertEqual(len(rows),40)
        blind=json.loads(Path('artifacts/query_opportunity_audit_v1/blind_review.json').read_text())
        self.assertEqual([r['sample_id'] for r in rows],[r['sample_id'] for r in blind])
        for r in rows:
            self.assertEqual(r['review_type'],'assistant_visual_review')
            self.assertIsNone(r['human_review']);self.assertIs(r['evidence_verified'],False)
            self.assertTrue(r['original_viewed'])

if __name__=='__main__':unittest.main()
