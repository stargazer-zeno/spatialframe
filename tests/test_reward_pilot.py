"""Reward pilot invariants: isolation, neutral ties and true teacher categories.

Run with unittest discovery. Synthetic paired data and records verify reward
semantics without GPU/model loading or changing frozen experimental resources.
"""
import unittest
from mirrorframe.reward_pilot import select
from mirrorframe.reward_pilot_report import normalized,teacher_category
from mirrorframe.reward_pilot_training import reward
from mirrorframe.visual_training import lr_factor


def record(side,call=0,text=None,status='ok'):
    return dict(reason=None if side else 'format',semantic_answer=side,tool_requests=call,
        tool=dict(status=status),turns=[dict(raw=dict(text=text if text is not None else '{"action":"answer","semantic_answer":"'+side+'"}'))])


class RewardPilotTests(unittest.TestCase):
    def test_accuracy_neutralizes_correct_mixed_actions(self):
        rr=[record('left',k) for k in (0,0,1,1)]
        neutral,std=normalized([reward(r,'left',0.) for r in rr])
        self.assertEqual(neutral,[0.]*4);self.assertEqual(std,0)
        penalized,_=normalized([reward(r,'left',.02) for r in rr])
        self.assertGreater(penalized[0],.8);self.assertLess(penalized[2],-.8)

    def test_no_call_bonus_and_invalid_answer(self):
        self.assertEqual(reward(record('right',1),'left',0.),0.)
        self.assertEqual(reward(record('left',1),'left',0.),1.)
        self.assertEqual(reward(record(None,1,text='bad'),'left',.02),-.02)
        with self.assertRaises(ValueError):reward(record('left'),'left',.1)

    def test_teacher_separates_format_and_content(self):
        self.assertEqual(teacher_category(record(None,text='bad'),record('left',1),'left'),'direct_format_failure_fixed_correct')
        self.assertEqual(teacher_category(record('right'),record('left',1),'left'),'direct_content_wrong_fixed_correct')
        self.assertEqual(teacher_category(record('right'),record('left',1,status='unavailable'),'left'),'tool_unavailable')
        self.assertEqual(teacher_category(record('left'),record('left',1),'left'),'both_correct')

    def test_stratified_pairs_and_isolation(self):
        rows=[]
        for split,count in [('old_train',80),('calibration',53)]:
            for i in range(count):
                group=f'{split}-{i}'
                for frame in ('body','screen'):
                    rows.append(dict(source_group=group,pair_id=group,image_sha256=group,
                        question_id=group+frame,frame=frame,part='upper' if i%2 else 'lower',split=split))
        train,cal=select(rows)
        self.assertEqual(len(train),64);self.assertEqual(len({r['source_group'] for r in train}),32)
        self.assertEqual(sum(r['part']=='upper' for r in train),32)
        self.assertEqual(select(rows),(train,cal))
        rows[-1]['image_sha256']=train[0]['image_sha256']
        with self.assertRaises(ValueError):select(rows)

    def test_registered_schedule(self):
        lr=[lr_factor(i,16,2) for i in range(1,17)]
        self.assertEqual(lr[1],1);self.assertEqual(lr[-1],0)
        self.assertEqual(sum(v>0 for v in lr),15)


if __name__=='__main__':unittest.main()
