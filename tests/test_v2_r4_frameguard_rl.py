"""Check R4 pooling, guarded routes, expected utility and OOF budget selection.

Run via unittest with src and scripts on PYTHONPATH. Uses synthetic cyclic logits only.
"""
import unittest

import numpy as np
import torch

from v2_r4_train_and_eval import candidate_votes, choose_points, cyclic, features, loss_for, winner


class FrameGuardTests(unittest.TestCase):
    def test_physical_rotation_and_temperature(self):
        z = [[1,3,0,0],[3,0,0,1],[0,0,1,3],[0,1,3,0]]
        rows = cyclic(z)
        self.assertTrue(np.all(rows.argmax(1)==1))
        for shift in range(4):
            reindexed = cyclic(z[shift:]+z[:shift]).mean(0)
            np.testing.assert_allclose(np.roll(reindexed,shift),rows.mean(0))
        self.assertLess(cyclic(z,2.5).max(),rows.max())
        self.assertEqual(winner(np.array([.5,.5]),['right','left']),1)
        with self.assertRaises(ValueError):
            cyclic([[1,2]])

    def test_soft_anatomy_below_cutoff(self):
        obs = dict(scores=[1.,2.9],candidates=[dict(anatomy='left_hind'),dict(anatomy='right_front')])
        best,gap,top,p = candidate_votes(obs,['left','right'])
        self.assertEqual((best,top),(2.9,1))
        self.assertAlmostEqual(gap,1.9)
        self.assertTrue(0<p[0]<p[1]<1)

    def test_post_information_cannot_change_route_input(self):
        opts = ['left','right']
        z = [[4,0],[0,4]]
        flips = [[0,4],[4,0]]
        it = dict(id='q',source_group='g',question='Which hand is raised?',options=opts,image_sha256='img')
        raw = dict(id='q',values=[dict(direct=r,marked=r) for r in z])
        dual = dict(id='q',group='g',options=opts,applied={'local/clean':True,'local/flip':True},
                    scores={'local/clean':z,'local/flip':z},proposals={'local/flip':'right'})
        local = dict(id='q',vote=0,logits=z)
        obs = dict(id='q',image_sha256='img',scores=[4],candidates=[dict(anatomy='left')])
        geo = dict(id='q',frame='egocentric_body')
        row = (it,raw,dual,local,obs,geo,dict(id='q'),None)
        clean,fault = [features(row,'local',k) for k in ('clean','flip')]
        self.assertEqual(clean['pre'],fault['pre'])
        self.assertTrue(clean['guard'])
        self.assertEqual(clean['mask'].tolist(),[True,False,False,False])
        self.assertEqual(fault['mask'].tolist(),[True,True,False,False])
        dual['scores']['local/flip'] = flips
        self.assertTrue(features(row,'local','flip')['guard'])

    def test_exact_joint_objective(self):
        route = torch.tensor([0.],requires_grad=True)
        answer = torch.tensor([[0.,0.,-1e4,-1e4]],requires_grad=True)
        d = dict(n=torch.tensor([2]),geo=torch.tensor([1]),hard=torch.tensor([1]),
                 raw=torch.tensor([0]),clean=torch.tensor([True]))
        y = torch.tensor([1])
        value = loss_for('RL',route,answer,d,y,.05)
        pi = np.array([.5,.25,.25])
        ref = np.array([.1,.9*.05,.9*.95])
        expected = -np.dot(pi,[0,-.55,.95])+.05*np.dot(pi,np.log(pi/ref))
        self.assertAlmostEqual(value.item(),expected,places=6)
        value.backward()
        self.assertTrue(torch.isfinite(route.grad).all())

    def test_budget_selected_on_held_predictions(self):
        oof = {0.:(np.array([.2,.8]),np.array([1,1]))}
        high,bal,_ = choose_points(oof,np.array([0,0]),np.array([0,1]))
        self.assertEqual((high['hits'],bal['calls']),(2,1))
