"""MQ205 tests for single-view selection and head order before GPU regression.

Run unittest discovery with test_mq205_lock.py. All poses are synthetic.
"""
import unittest
import numpy as np
from mq205_lock import choose_ids,cross,inputs,decisions


class Cross(unittest.TestCase):
    def setUp(self):
        self.frame = (0,0,20,20)

    def test_nearest(self):
        boxes = [self.frame,(1,1,8,8),(0,0,20,20),(9,9,11,11)]
        self.assertEqual(choose_ids(boxes,3,np.array([True,False,True]))[0],[3,1])

    def test_tie(self):
        boxes = [self.frame,(1,1,5,5),(15,15,19,19)]
        self.assertEqual(choose_ids(boxes,2,np.ones(2,bool))[0],[0,0])

    def test_one_tie(self):
        boxes = [self.frame,(1,1,5,5),(8,8,12,12)]
        self.assertEqual(choose_ids(boxes,2,np.ones(2,bool))[0],[2,0])

    def test_overflow(self):
        self.assertEqual(choose_ids([self.frame]*9,9,np.ones(8,bool))[0],[0,0])

    def test_empty(self):
        r = dict(boxes=[self.frame],info=dict(people=0),joints=[np.ones((133,3))])
        a,t = inputs([r])
        self.assertFalse(a["good"].any())
        self.assertFalse(a["uv"].any())
        self.assertEqual(t,[["no_person"]*2])

    def test_invalid(self):
        r = dict(boxes=[self.frame,(2,2,10,10)],info=dict(people=1),joints=[None,np.ones((133,3))])
        self.assertEqual(inputs([r])[1],[["no_pose"]*2])

    def test_order(self):
        p = np.array([[[1,-1,0],[0,1,-1]]])
        t = cross(p)
        self.assertEqual(t.shape,(1,4,1,2,2))
        np.testing.assert_array_equal(t[0,:,0,0],[[-1,1],[1,-1],[-1,-1],[1,1]])
        np.testing.assert_array_equal(t[0,:,0,1],[[1,0],[0,1],[1,1],[0,0]])

    def test_boundary(self):
        z = np.array([[1e-7,-1e-7,1.],[2,3,4]])
        np.testing.assert_array_equal(decisions(z,np.array([True,False])),[[0,0,1],[0,0,0]])

    def test_unpaired(self):
        with self.assertRaises(ValueError):
            cross(np.zeros((2,3,3)))
