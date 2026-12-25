"""MQ13 checks on synthetic inputs. Use unittest discover -s tests -p test_mq13.py."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq13_roles import analyze
from mq13_joint import joint, pair_sensitivity
from mq13_data import clusters, donors, parse_input, transform, ORDER
from mq13_read import compare, decisions, stats, transitions, evaluate


class MindCube(unittest.TestCase):
    def test_swap_and_roll(self):
        question = f"Views {ORDER}: From the viewpoint presented in image 2, what is to the left of the cup?"
        r = dict(images=["1","2","3","4"], id="among_4",
                 question=question+" A. plate B. hat C. door D. sink")
        _, cell, opts = parse_input(r)
        self.assertEqual(cell,(2,"left"))
        perm = [0,3,2,1]
        rev = transform(question,opts,"swap",perm)
        self.assertIn("(front, right, back, and left)",rev)
        self.assertIn("image 2, what is to the left of the cup?",rev)
        self.assertIn("A. hat B. door C. sink D. plate",transform(question,opts,"roll",perm))
        self.assertNotIn("cup",transform(question,opts,"options",perm))

    def test_group_transitivity(self):
        g = [(str(i), "p", "o", tuple(w)) for i,w in enumerate(("abcd","bcde","cdef","wxyz"))]
        self.assertEqual(sorted(map(len,clusters(g))),[1,3])
        perm = donors(g)
        self.assertEqual(sorted(perm),list(range(4)))
        self.assertTrue(all(i//2 != j//2 for i,j in enumerate(perm)))

    def test_paired_diagnostic(self):
        order = np.array([np.roll(np.arange(4),i) for i in range(8)])
        correct = np.array([3,1,0,2,1,3,2,0])
        values = 2.*(order == correct[:,None])
        # The single outlier favors an incorrect object, but not enough to
        # outweigh the remaining answers when all eight scores are available.
        values[0,0] = 3
        np.testing.assert_equal(joint(values,order),correct)
        np.testing.assert_equal(joint(np.zeros_like(values),order),np.full(8,-1))

    def test_reciprocal_clusters(self):
        hits = np.zeros((32,6,8),bool)
        hits[:16,0] = True
        hits[16:,1] = True
        pairs = [(i+16)%32 for i in range(32)]
        r = pair_sensitivity(hits,pairs)
        self.assertEqual(r["ci_pp"],[0.,0.])
        self.assertEqual((r["full_only"],r["control_only"]),(128,128))

    def test_source_not_slot(self):
        # Views in original order have background objects 0,1,2,3.
        y = np.tile([3,1,0,2,1,3,2,0],(32,6,1))
        y[:,5] = y[:,0,[0,1,6,7,4,5,2,3]]
        p = np.tile(np.arange(4).repeat(2),(32,6,1))
        p[:,5] = np.array([0,3,2,1]).repeat(2)
        p[0,0,0] = -1
        result = analyze(p,y)
        self.assertEqual(result["modes"]["full"]["counts"],[0,0,255,0])
        self.assertEqual(result["modes"]["swap"]["counts"],[0,0,256,0])
        self.assertEqual(result["swap"]["change"]["both_background"],128)
        self.assertEqual(result["swap"]["change"]["old_background_after_swap"],0)
        self.assertEqual(result["swap"]["hold"]["both_background"],127)

    def test_tie_unresolved(self):
        obj, letter = decisions(np.array([[1,1,0,0],[2,3,4,1]]),np.array([[0,1,2,3],[1,2,3,0]]))
        self.assertEqual(obj.tolist(),[-1,3])
        self.assertEqual(letter.tolist(),[-1,2])
        p = np.full((1,8), -1)
        z = stats(p,np.zeros((1,8)))
        self.assertEqual((z["same_object_consistent"], z["correct"], z["unresolved"]),(0,0,8))

    def test_correct_change(self):
        p = np.array([1,1,2,-1])
        q = np.array([3,2,2,0])
        t = transitions(p,q,np.ones(4),np.full(4,3),np.full(4,True))
        self.assertEqual((t["changed"],t["both"],t["changed_not_both_correct"]),(2,1,1))
        self.assertEqual(t["both_valid"],3)

    def test_resample_whole_cluster(self):
        x = np.array([[1],[1],[1],[0]],bool)
        y = np.array([[0],[0],[0],[1]],bool)
        r = compare(x,y,np.array([[0,1],[0,1]]))
        self.assertEqual(r["ci_pp"],[50.,50.])
        self.assertEqual((r["clusters_win"],r["clusters_lose"]),(1,0))

    def test_perfect_reordered_answers(self):
        y = np.tile([0,1,2,3,1,0,3,2],(32,6,1))
        y[:,5] = y[:,0,[0,1,6,7,4,5,2,3]]
        order = np.tile(np.arange(4),(32,6,8,1))
        order[:,4] = np.roll(order[:,0],-1,axis=-1)
        logits = (order==y[...,None]).astype(float)
        q = evaluate(logits,y,order)
        self.assertEqual(q["roll"]["same_letter"],0)
        self.assertEqual(q["roll"]["same_semantic"],256)
        self.assertEqual(q["swap"]["change"]["both"],128)
        self.assertTrue(q["switch_screen"])
        self.assertFalse(q["visual_gain"])
