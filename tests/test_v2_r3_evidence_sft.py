"""Exercise R3 evidence, supervision and seal contracts with small CPU fixtures.

Run via unittest discovery. Synthetic rows check interventions, physical logits
and train fold selection without loading weights or evaluation data.
"""
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v2_r3_build_data import disjoint,evidence,fault,normal_box,schedule,semantic,summary
from v2_r3_forward_and_gate import predictions,threshold
from v2_r3_recount import outcomes


class EvidenceSFT(unittest.TestCase):
    def setUp(self):
        self.view = evidence('local','left hind',[0,0,.4,.4],-.23,[])

    def test_semantic_counterfactuals(self):
        for prefix in 'ABCD':
            self.assertEqual(semantic(prefix+'. Right rear'),'right hind')
        self.assertEqual(fault(self.view,'flip',[])['proposed'],'right hind')
        self.assertEqual(fault(self.view,'flip',[])['box'],self.view['box'])
        self.assertIn('margin=0.23',summary(self.view,'egocentric_body'))

    def test_wrong_box(self):
        c = [([.2,.2,.9,.9],'right hind'),([.5,.5,.8,.8],'right front')]
        wrong = fault(self.view,'wrong_box',c)
        self.assertTrue(disjoint(self.view['box'],wrong['box']))
        self.assertEqual(wrong['proposed'],'right front')
        self.assertIsNone(fault(self.view,'wrong_box',c[:1]))
        self.assertIsNone(normal_box([4,2,1,7],(8,8)))

    def test_cyclic_axis(self):
        z = [[0,3],[4,1]]
        self.assertEqual(predictions(z),[1,1])
        self.assertEqual(outcomes(z,1),[True,True])
        self.assertEqual(outcomes(z[::-1],1),[False,False])

    def test_gate_tie_prefers_fewer_calls(self):
        self.assertEqual(threshold([dict(margin=1,gain=-1)]),-1)

    def test_balanced_exposures(self):
        seed = 20261125
        rows = [dict(id=str(i),options=['left','right'],local=self.view,
                hybrid={str(seed):self.view},candidates=[([.5,.5,.8,.8],'right')],family='human2')
                for i in range(2247)]
        labels = {r['id']:dict(n=2,answer='B',family='human2') for r in rows}
        corpus = schedule(rows,labels,seed)
        from collections import Counter
        self.assertEqual(Counter(r['kind'] for r in corpus),
            dict(clean=1573,direct=1348,boundary=674,wrong_box=449,flip=450))
        self.assertEqual(len({(r['id'],r['shift']) for r in corpus}),4494)
        self.assertTrue(all('AB'[1-r['shift']]==r['target'] for r in corpus))
