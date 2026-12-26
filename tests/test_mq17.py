"""Synthetic tests of MQ17 mask geometry and question isolation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mq17_data import box, design, separate, inside, digest, render
from mq17_infer import batches


class MaskTest(unittest.TestCase):
    def test_near_edges(self):
        size=(120,100)
        points=[[0,1],[119,99]]
        m,_=design(points,size,'a')
        self.assertEqual(m,design(points,size,'a')[0])
        for i in range(2):
            real=m['hand'+str(i)]
            ref=m['hand_ref'+str(i)]
            self.assertEqual(real[2],ref[2])
            self.assertTrue(inside(points[i],real))
            self.assertFalse(inside(points[1-i],real))
            for region in ('hand0','hand1'):
                self.assertTrue(separate(ref,m[region]))
            for b in (real,ref):
                self.assertTrue(all(0<=b[k]<=size[k]-b[2] for k in (0,1)))

    def test_anonymous_arm_order_and_filters(self):
        joints=[[0,0,0] for _ in range(133)]
        joints[7:11]=[[80,20,1],[20,20,1],[80,80,1],[20,80,1]]
        points=[[20,80],[80,80]]
        m,why=design(points,(100,100),'abc',joints)
        self.assertEqual(why,'ok')
        self.assertEqual(m['arm0'],box([20,41],12,(100,100)))
        joints[7],joints[8]=joints[8],joints[7]
        joints[9],joints[10]=joints[10],joints[9]
        self.assertEqual(design(points,(100,100),'abc',joints)[0],m)
        joints[7][2]=.2
        m,why=design(points,(100,100),'abc',joints)
        self.assertEqual(why,'joint_filter')
        self.assertEqual(len(m),4)
        joints[7]=[20,80,1]
        self.assertEqual(design(points,(100,100),'abc',joints)[1],'arm_center_overlap')

    def test_render_independent_and_equal_area(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'test.png'
            Image.new('RGB',(100,100)).save(p)
            points=[[20,20],[80,80]]
            masks,_=design(points,(100,100),'a')
            rows=[dict(image=str(p),sha=digest(p),group='mirror',masks=masks,
                       points=points,text=['first','second'])]
            batch=list(batches(rows))
            self.assertEqual(len(batch),1)
            self.assertEqual(len(batch[0]),10)
            for (_,mode,j),text,img in batch[0]:
                self.assertEqual(text,rows[0]['text'][j])
                self.assertEqual(img.tobytes().count(bytes([128])),0 if mode=='original' else 3*12*12)
            rows[0]['sha']='bad'
            with self.assertRaises(ValueError):
                list(render(rows))
