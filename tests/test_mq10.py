"""P0 offline checks. Run unittest discover -s tests -p test_mq10.py."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq10_evidence import contact_pairs, distances, metrics, paired
from mq10_crops import plan, summarize
from mq10_audit import options
from mq10_crop_audit import diagnose


def synthetic():
    rows,truth = [],[]
    for s,n in (("mirror",1),("visor",2)):
        for k in range(2):
            sha = s+str(k)
            for t in range(n):
                key = sha+str(t)
                rows.append(dict(id=key,sha=sha,points=[[13,7],[80,66]],size=[100,80]))
                truth.append(dict(id=key,pair=sha,source=s,target=t))
    return rows,truth


class P0(unittest.TestCase):
    def test_letter_bias_and_paired_diagnostic(self):
        # B always wins, but the correct assignment has higher total utility.
        frame = {0: [(0, 2), (0, 4)], 1: [(0, 4), (0, 2)]}
        s, a = diagnose([frame], True)
        self.assertEqual((s["fixed_B"], s["changed"], s["strict"], s["joint"]), (2, 2, 0, 1))
        self.assertEqual(a["positive_in_both_orders"], 1)
        s, a = diagnose([{0: frame[0], 1: frame[0]}], True)
        self.assertEqual((s["same_crop"], a["sum_tied"], a["sum_positive"]), (1, 1, 0))
        s, a = diagnose([{0: [(1, 1), (2, 2)]}], False)
        self.assertEqual((s["individual_ties"], s["hit"], s["changed"], a), (2, 0, 0, {}))

    def test_exact_groups(self):
        def frame(name,side,sha):
            return dict(object_name=name,contact_side=side,sha256=sha,
                        left_box=[0,1,2,3],right_box=[4,1,6,3])
        records = [frame("cup","left","z"),frame("cup","right","y"),
                   frame("cup","left","a"),frame("cups","right","b")]
        np.testing.assert_equal(contact_pairs(records),[[2,1]])
        self.assertEqual(len(options([0,1,2],[3,4])),6)
        for opt in options([0,1,2],[3,4]):
            self.assertEqual(len({i for p in opt for i in p}),4)

    def test_strict_and_ties(self):
        y = np.array([0,1,1,0])
        s = np.array([[-2,1],[3,2],[2,3],[-1,-4]])
        a = paired(s,y)
        self.assertEqual((a["strict"],a["joint"],a["changed"]),(1,2,1))
        b = metrics(np.array([[0,0],[2,-2]]),np.array([0,1]))
        self.assertEqual((b["both"],b["hit"],b["ties"]),(0,0,2))

    def test_no_cross_image_broadcast(self):
        h = np.array([[[1,0],[5,0]],[[0,1],[4,2]]])
        d = distances(h,h)
        self.assertEqual(d.shape,(4,2))
        np.testing.assert_allclose(distances(h[:,::-1],h),-d)
        self.assertTrue((d[::2]<0).all() and (d[1::2]>0).all())

    def test_crops(self):
        rows,_ = synthetic()
        source = {r["id"]:r for r in rows}
        jobs = list(plan(rows))
        self.assertEqual(len(jobs),6*len(rows))
        for a,b in zip(jobs[::2],jobs[1::2]):
            self.assertEqual(a["boxes"],b["boxes"][::-1])
            self.assertEqual(a["sha"]!=source[a["id"]]["sha"],a["condition"]=="wrong")
            self.assertEqual(a["sha"][:-1],source[a["id"]]["sha"][:-1])
            for x,y,u,v in a["boxes"]:
                self.assertTrue(0<=x<u<=100 and 0<=y<v<=80 and u-x==v-y)
        for i in range(0,len(jobs),6):
            self.assertEqual(len({b[2]-b[0] for j in jobs[i:i+4] for b in j["boxes"]}),1)

    def test_swap_restored_and_constant_output_rejected(self):
        rows,truth = synthetic()
        jobs = list(plan(rows))
        targets = {r["id"]:r["target"] for r in truth}
        logits = [dict(r,ab=([0,1] if (targets[r["id"]]^r["order"]) else [1,0])) for r in jobs]
        scores = summarize(rows,truth,jobs,logits)
        self.assertEqual(scores["visor"]["hands"]["strict"],2)
        self.assertEqual(scores["mirror"]["hands"]["both"],2)
        for item in logits:
            item["ab"] = [1,0]
        scores = summarize(rows,truth,jobs,logits)
        self.assertEqual(scores["visor"]["hands"]["joint"],0)
        self.assertEqual(scores["mirror"]["hands"]["hit"],0)
        with self.assertRaises(AssertionError):
            summarize(rows,truth,jobs,logits[::-1])
