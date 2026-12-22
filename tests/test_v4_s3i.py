"""Exercise AV2 relative-frame prelabels, intervention and split safeguards.

Run via unittest discovery with src:scripts. Synthetic poses, detections
and fabricated response records never enter the real scoring directories.
"""
from itertools import permutations
from math import cos, sin, pi
import unittest

from mirrorframe.av2_input_v4 import parse
from v4_av2_packet import sentence
from v4_s1_review import merge_responses
from v4_s3i_observe import queries, decide
from v4_s3i_score import prelabel, review_groups, pairs, joint


def car(i,x,y,a=0.):
    return dict(track_uuid=i,tx_m=x,ty_m=y,tz_m=0.,qw=cos(a/2),qx=0.,qy=0.,qz=sin(a/2))


class Swaps(unittest.TestCase):
    def test_axes_and_unusable(self):
        rows=[car('a',0,0),car('b',0,5,pi),car('c',1,6)]
        self.assertEqual(prelabel(rows,0,1)[0],0)
        self.assertEqual(prelabel(rows,1,0)[0],0)
        self.assertEqual(prelabel(rows,2,0)[0],1)
        self.assertIsNone(prelabel(rows,1,2)[0])
        rows[2]=car('c',20,3)
        self.assertIsNone(prelabel(rows,0,2)[0])
        rows[2]=car('c',0,-2)
        self.assertEqual(prelabel(rows,0,2)[0],1)
        rows[2]=car('a',4,5)
        with self.assertRaises(ValueError):
            prelabel(rows,0,1)

    def test_pairs_preserve_other_role(self):
        rows={}
        for r in queries('dev'):
            q=parse(r['question'])
            self.assertTrue(q.body)
            self.assertEqual(set(r),{'question','options','id','image_sha256'})
            rows[r['id']]=dict(viewer=q.viewer,target=q.target,group='a',site='s')
        self.assertEqual(len(rows),6)
        for varied,fixed in [('target','viewer'),('viewer','target')]:
            p=pairs(rows,varied)
            self.assertEqual(len(p),3)
            for i,j in p:
                self.assertEqual(rows[i][fixed],rows[j][fixed])
                self.assertNotEqual(rows[i][varied],rows[j][varied])
        rows.pop(next(iter(rows)))
        self.assertEqual(len(pairs(rows,'viewer')),2)
        self.assertEqual(len(pairs(rows,'target')),2)

    def test_joint_errors_are_not_correct_changes(self):
        rows={'a':dict(answer=0,group='k',site='s'),'b':dict(answer=1,group='k',site='s')}
        ans={i:dict.fromkeys(('base','viewer','target','both','heading','screen'),1-r['answer'])
             for i,r in rows.items()}
        ans['a']['viewer']=0
        ans['b']['viewer']=1
        out=joint([('a','b')],rows,ans)
        self.assertEqual(out['scores']['base']['neither'],1)
        self.assertEqual(out['scores']['base']['correct_change_pattern'],1)
        self.assertEqual(out['viewer_minus_base']['wins'],1)
        self.assertEqual(joint([],rows,ans),{'n':0})

    def test_swap_heading_rebound_and_target_not_charged(self):
        dets=[dict(box=[0,0,20,20]),dict(box=[40,0,60,20])]
        state=dict(match={'red':0,'blue':1},dets=dets,size=[60,30],
                   rings={'red':[10,10],'blue':[50,10]},yaw=123.)
        bank={}
        for j,(name,yaw) in enumerate([('red',0),('blue',180)]):
            angle=dict(azimuth_deg=yaw)
            bank[name]=dict(full=angle,local=dict(best=j,dets=dets,oa=angle,oa_sec=5,detect_sec=1))
        for v,t in permutations(bank):
            row=decide(sentence(v,t,True,'base'),['left','right'],state,bank)
            self.assertEqual(row['decisions']['target']['oa'],0)
            self.assertEqual(row['decisions']['both']['oa'],1)
            self.assertEqual(row['decisions']['viewer']['sec'],6)
            self.assertEqual(row['heading'],0)
        self.assertEqual(state['yaw'],123.)
        self.assertIsNotNone(bank['blue']['local']['oa'])

    def test_tail_draw_and_expansion(self):
        ids=[str(i) for i in range(41)]
        order,groups=review_groups(ids)
        self.assertEqual((order,groups),review_groups(ids[::-1]))
        self.assertEqual([len(r['group']) for r in groups],[20,20,1])
        item=groups[0]['sample']
        for choice in ('right','invalid','uncertain'):
            packet=dict(seal='s',split='dev',answers={item:dict(choice=choice)})
            status=merge_responses(groups,dict.fromkeys(ids,'left'),'s','dev',[packet])
            self.assertEqual(status['expanded'],[0])
            self.assertEqual(status['reviewed'],1)
            self.assertEqual(len(status['pending']),21)
            self.assertFalse(status['evidence_verified'])
        with self.assertRaises(ValueError):
            review_groups(ids+ids)

    def test_inverse_rotation_is_independent_of_quaternion_sign(self):
        from v4_s3i_check import inverse_rotate
        for s in (1,-1):
            r=inverse_rotate([s*cos(pi/4),0,0,s*sin(pi/4)],[0,5,1])
            for a,b in zip(r,[5,0,1]):
                self.assertAlmostEqual(a,b)
        with self.assertRaises(ValueError):
            inverse_rotate([0,0,0,0],[1,0,0])
