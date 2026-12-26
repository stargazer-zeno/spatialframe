"""Synthetic group separation, transformation, fit, pairing and scoring tests. Use unittest."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq16_data import split
from mq16_features import MODES, prompt, view
from mq16_fit import components, direct, regress, ridge
from mq16_patch import donors
from mq16_score import pairs, arm, Cluster, paired_report


def item(i,q):
    return dict(id=str(i),question=q,sha=str(i),options=["A.Left","B. Right"])


class Mirror(unittest.TestCase):
    def test_group_closure(self):
        rows=[(item(i,k),dict(source_group=g,image_sha256=s))
              for i,(k,g,s) in enumerate([("a","a",1),("a","b",2),("b","b",3),("c","d",3),
                                            ("d","e",4),("e","f",5)])]
        folds=split(rows)
        self.assertEqual(folds[:4],[0]*4)
        self.assertNotEqual(folds[4],0)
        self.assertEqual(folds,split(rows))

    def test_letter_spaces(self):
        r=item(1,"Q")
        self.assertIn("A. Right\nB.Left",prompt(r,"swap"))
        self.assertEqual(prompt(r,"native"),prompt(r,"text"))
        self.assertNotIn("A.Left",prompt(r,"word"))
        z=np.zeros((len(MODES),1,6))
        z[0,0,1]=4
        z[1,0,0]=2
        z[2,0,5]=5
        out=direct(z)
        self.assertEqual(out["ensemble"][0],3)
        self.assertGreater(out["word"][0],0)

    def test_image_orbit(self):
        from PIL import Image
        im=Image.fromarray(np.arange(12,dtype=np.uint8).reshape(3,4))
        for mode in ("h","v","r"):
            self.assertEqual(view(view(im,mode),mode).tobytes(),im.tobytes())
        self.assertEqual(view(view(im,"h"),"v").tobytes(),view(im,"r").tobytes())
        self.assertEqual(view(im,"h").getpixel((0,0)),3)

    def test_characters_and_roll(self):
        rng=np.random.default_rng(23)
        x,y,p,t=rng.normal(size=(4,6,5))
        got=components(t+x+y+p,t-x+y-p,t-x-y+p,t+x-y-p)
        for k,a in zip(("X","Y","P","roll"),(x,y,p,x+y)):
            np.testing.assert_allclose(got[k],a,atol=1e-14)

    def test_dual_matches_primal(self):
        rng=np.random.default_rng(47)
        x=rng.normal(size=(11,5))+4
        y=np.sign(x[:,0]-4)
        penalties=[rng.normal(size=x.shape),rng.normal(size=x.shape)]
        w,b=ridge(x,y,penalties)
        f=x-x.mean(0)
        a=np.vstack([f,*penalties])
        reg=np.sum(f*f)/len(y)
        ref=np.linalg.solve(a.T@a+reg*np.eye(len(w)), f.T@(y-y.mean()))
        np.testing.assert_allclose(ref,w,atol=1e-12)
        self.assertAlmostEqual(b,y.mean()-x.mean(0)@w)

    def test_no_fit_from_held_labels_or_transforms(self):
        h=np.random.default_rng(20).normal(size=(len(MODES),20,3,7))
        y=np.tile([-1,1,1,-1,1],4)
        folds=np.arange(20)%4
        a,aw=regress(h,y,folds)
        y[folds==1]*=-1
        h[4:,folds==1]*=100
        b,bw=regress(h,y,folds)
        for k in a:
            np.testing.assert_array_equal(a[k][folds==1],b[k][folds==1])
        for k in aw:
            if k.endswith("_1"):
                np.testing.assert_array_equal(aw[k],bw[k])

    def test_strict_pairs_and_donors(self):
        rows=[item(i,q) for i,q in enumerate(["a","a","b","a","a","a"])]
        rows[-1]["options"][0]="A. Left"
        y=np.array([-1,-1,1,1,1,1])
        ix=pairs(rows,y)
        self.assertEqual(ix.tolist(),[[0,3],[1,4]])
        self.assertEqual(donors(rows).tolist(),[1,3,-1,4,0,-1])
        p=np.array([0,1,1,1,-1,-1])
        stat=arm(p,y,ix)
        self.assertEqual((stat["both"],stat["unresolved"],stat["both_wrong"]),(0,1,1))
        rows[1]["sha"]=rows[0]["sha"]
        with self.assertRaises(ValueError):
            donors(rows)

    def test_cluster_bootstrap_is_row_weighted(self):
        c=Cluster(["a"]*3+["b"])
        d=c.diff(np.array([1,1,1,0],bool),np.array([0,0,0,1],bool))
        self.assertEqual(d["delta_pp"],50)
        self.assertEqual(d["ci_pp"],[-100.,100.])

    def test_perfect_native_cannot_pass_method(self):
        rows=[item(i,str(i//2)) for i in range(12)]
        idx=[dict(part="ear",fold=i//2%4) for i in range(12)]
        y=np.tile([-1,1],6)
        h=np.random.default_rng(17).normal(size=(len(MODES),12,3,5))
        m,_=regress(h,y,np.arange(12)%4)
        m.update(direct(np.zeros((len(MODES),12,6))))
        m["last"]=m["pen_X"]=y.astype(float)
        s=paired_report(m,y,rows,idx)
        self.assertEqual(s["arms"]["pen_X"]["both"],6)
        self.assertFalse(s["gate"]["method"])
