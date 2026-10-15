"""Check frozen fixed-mode selection and raw-action scoring integrity.

Run with unittest discovery; fabricated metrics/outputs test gates only and are
never included in research result files.
"""
import copy
import unittest
from mirrorframe.trajectory_evaluation import choose_fixed,parsed_record


class TrajectoryEvaluationTests(unittest.TestCase):
    def value(self,pairs,total,left=.8,right=.8,tokens=100):
        return dict(pair_correct=pairs,total_correct=total,recalls=dict(body_left=left,body_right=right),
                    macro_recall=(left+right)/2,generated_tokens=tokens)

    def test_selection_guard_precedes_accuracy(self):
        baseline=self.value(20,60)
        regressed=self.value(30,80,right=.74)
        self.assertEqual(choose_fixed(dict(ST=baseline,FIXED=regressed)),('ST',['ST']))
        improved=self.value(21,61,right=.75)
        self.assertEqual(choose_fixed(dict(ST=baseline,FIXED=improved))[0],'FIXED')

    def test_tie_and_cost_are_predeclared(self):
        values=dict(ST=self.value(20,60),FIXED=self.value(20,60))
        self.assertEqual(choose_fixed(values)[0],'ST')
        values['FIXED']['generated_tokens']=99
        self.assertEqual(choose_fixed(values)[0],'FIXED')

    def test_raw_reparse_rejects_repaired_answer_or_dispatch(self):
        row=dict(group='DYNAMIC',turns=[dict(raw=dict(text='{"action":"answer","semantic_answer":"left"}',generated_tokens=10))],
                 action=dict(action='answer',semantic_answer='left'),semantic_answer='left',reason=None,
                 tool_invocations=0,generated_tokens=10)
        self.assertEqual(parsed_record(row),('left',None))
        other=copy.deepcopy(row);other['semantic_answer']='right'
        with self.assertRaisesRegex(ValueError,'cached parse'):parsed_record(other)
        other=copy.deepcopy(row);other['tool_invocations']=1
        with self.assertRaisesRegex(ValueError,'dispatch'):parsed_record(other)
        other=copy.deepcopy(row);other['turns'][0]['raw']['generated_tokens']=33;other['generated_tokens']=33
        with self.assertRaisesRegex(ValueError,'decision budget'):parsed_record(other)
