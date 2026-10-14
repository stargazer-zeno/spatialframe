"""Check assisted training provenance gates and prompt/target separation.

Run with unittest discovery. Uses synthetic reviewed train records, no GPU or
model dependencies; verifies the independent-evidence trainer stays gated.
"""
import copy
import unittest
from mirrorframe.assisted_sft import example, training_observations
from mirrorframe.train import make_example


class AssistedSFTTests(unittest.TestCase):
    def row(self):
        return dict(split='train',question='人物的手属于哪一侧？',frame='body',
            semantic_answer='left',body_identity='left',target_box=[1,2,3,4],owner_box=[0,0,10,10],
            label_origin='machine_assisted_human_reviewed',evidence_verified=False,
            human_review=dict(reviewer_id='001',confirmed_fields=dict(pair_verified=True,answerable=True,
                target_box=[1,2,3,4],owner_box=[0,0,10,10],identity='left')))

    def test_inputs_do_not_contain_labels(self):
        row=self.row(); changed=copy.deepcopy(row)
        changed.update(semantic_answer='right',body_identity='right',target_box=[5,6,7,8])
        changed['human_review']['confirmed_fields'].update(identity='right',target_box=[5,6,7,8])
        for task in ('answer','state'):
            a,target=example(row,task);b,other=example(changed,task)
            self.assertEqual(a,b);self.assertNotEqual(target,other)
            self.assertNotIn('001',a)
        self.assertEqual(set(example(row,'answer')[1]),{'semantic_answer'})
        self.assertEqual(set(example(row,'state')[1]['state']),{'frame','target_box','owner_box','body_identity'})

    def test_reject_dev_or_unreviewed_or_forged_evidence(self):
        for updates in ({'split':'dev'},{'human_review':None},{'evidence_verified':True},
                        {'label_origin':'machine'},{'body_identity':'unknown'}, {'target_box':[0,0,0,0]}):
            row=self.row();row.update(updates)
            with self.assertRaises(ValueError):example(row,'state')

    def test_reject_stale_confirmation(self):
        row=self.row();row['target_box']=[1,2,4,5]
        with self.assertRaises(ValueError):example(row,'answer')
        row=self.row();row['human_review']['confirmed_fields']['pair_verified']=False
        with self.assertRaises(ValueError):example(row,'state')

    def test_knee_uses_anonymous_hips(self):
        row=self.row();row.update(question='人的戴护膝的膝盖属于其自身的左侧还是右侧？',
            keypoints={'left_hip':[8,9],'right_hip':[2,9]})
        self.assertEqual(training_observations(row)['anonymous_anchors'],[[2,9],[8,9]])

    def test_formal_gate_unchanged(self):
        with self.assertRaises(ValueError):make_example(self.row(),'state')
        self.assertEqual(example(self.row(),'state')[1]['state']['body_identity'],'left')


if __name__=='__main__':unittest.main()
