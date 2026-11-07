"""V2 scientific invariants: budget aggregation, selection and gradient signals.

Run via unittest discovery; synthetic probabilities and paired inputs exercise
failure paths without a model/GPU. Real smoke and raw audit verify execution.
"""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch
from mirrorframe.answer_bandit_v2 import validate_splits,order_ids,learning_rate,choose,GRID
from mirrorframe.answer_bandit_v2_train import objective
from mirrorframe.answer_bandit_v2_report import compare_seed_average

spec=importlib.util.spec_from_file_location('v2_controller_test',Path(__file__).parents[1]/'scripts/run_answer_bandit_v2.py')
controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)


def split(prefix,n):
    return [dict(question_id=f'{prefix}{i}_{frame}',source_group=f'{prefix}{i}',pair_id=f'{prefix}{i}',image_sha256=f'{prefix}{i}',frame=frame) for i in range(n//2) for frame in ('body','screen')]


class AnswerBanditV2Tests(unittest.TestCase):
    def test_isolation_and_pairs(self):
        a,b,c=split('a',408),split('b',104),split('c',72);validate_splits(a,b,c)
        c[0]['image_sha256']=a[0]['image_sha256']
        with self.assertRaises(ValueError):validate_splits(a,b,c)
    def test_incomplete_pair_rejected(self):
        a,b,c=split('a',408),split('b',104),split('c',72);a[0]['frame']='screen'
        with self.assertRaises(ValueError):validate_splits(a,b,c)
    def test_schedule_truncation(self):
        self.assertEqual(learning_rate(8,1e-5),1e-5);self.assertEqual(learning_rate(306,1e-5),0.)
        self.assertGreater(learning_rate(102,1e-5),0.)
        self.assertEqual(sum(learning_rate(i,1)>0 for i in range(1,307)),305)
    def test_seed_order_equal_and_complete(self):
        rows=split('a',408);a=order_ids(rows,20261120,1)
        self.assertEqual(a,order_ids(rows,20261120,1));self.assertNotEqual(a,order_ids(rows,20261120,2));self.assertEqual(set(a),{r['question_id'] for r in rows})
    def test_selection_not_fallback(self):
        rows=[dict(pairs=20,correct=60,epoch=2,lr=1e-5,beta=.02),dict(pairs=20,correct=60,epoch=1,lr=3e-5,beta=.005)]
        self.assertEqual(choose(rows),rows[1])
        rows.append(dict(pairs=21,correct=59,epoch=3,lr=3e-5,beta=.005));self.assertEqual(choose(rows),rows[-1])
        with self.assertRaises(ValueError):choose([])
    def test_equal_search_grid(self):
        self.assertEqual(len(GRID),6);self.assertEqual([r['beta'] for r in GRID],[.02]*3+[.005]*3)
    def test_gpu_budget_sums_parallel(self):
        self.assertEqual(controller.used_seconds([{'seconds':100}],{'a':{'start':10},'b':{'start':20}},30),130)
    def test_reward_gradient_actual_actions(self):
        z=torch.tensor([0.,0.,0.],requires_grad=True);p=z.log_softmax(0);old=p.detach();ref=old.clone()
        loss,task,kl=objective(p,old,ref,[0,1],[1.,-1.],.02);loss.backward()
        self.assertLess(z.grad[0],0);self.assertGreater(z.grad[1],0);self.assertEqual(float(kl),0.)
    def test_zero_advantage_no_false_task_gradient(self):
        z=torch.tensor([0.,0.,0.],requires_grad=True);p=z.log_softmax(0)
        loss,task,kl=objective(p,p.detach(),p.detach(),[0]*8,[0.]*8,.02);loss.backward()
        self.assertEqual(float(task),0.);self.assertTrue(torch.allclose(z.grad,torch.zeros(3),atol=1e-7))
    def test_source_bootstrap_seed_mean_not_pseudoreplication(self):
        a=np.array([[[1,1],[0,0]],[[0,0],[1,1]],[[1,1],[0,0]]]);b=np.zeros_like(a);draw=np.array([[0,0],[1,1],[0,1]])
        result=compare_seed_average(a,b,draw);self.assertEqual(result['mean_pair_gain'],1.);self.assertEqual(result['mean_question_gain'],2.)
        self.assertAlmostEqual(result['pair_delta_ci95'][0],.3416666666666667)


if __name__=='__main__':unittest.main()
