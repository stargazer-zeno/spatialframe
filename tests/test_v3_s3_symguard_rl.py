"""Exercise S3 public geometry, hard guards, lazy expert calls, semantic order and paired learning.

Run via unittest discovery on CPU with src and scripts on PYTHONPATH. All fixtures are synthetic.
"""
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mirrorframe.spatial_grammar_v3 import SpatialQuerySpec
from mirrorframe.symguard_rl_v3 import Policy,features,kinematic_2d_operator,mask,objective,route_question,short_circuit
from v3_s3_recount import require_seal
from v3_s3_symguard_rl import datasets


def fixture(n=3):
    opts=['zebra','apple','dog','bird'][:n]
    return dict(id='q',kind='clean',frame='F_ALLO',relation='REL_LR',question='Which is left?',
                options=opts,proposal=0,margin=.99,flags=['clean'])


class PublicGeometry(unittest.TestCase):
    def test_pixel_only_inputs(self):
        class Restricted(dict):
            def __getitem__(self,key):
                if key in ('p','f_px','oa','fusion','sigma_p'):
                    raise AssertionError(key)
                return super().__getitem__(key)
            def get(self,key,default=None):
                if key in ('p','f_px','oa','fusion','sigma_p'):
                    raise AssertionError(key)
                return self[key] if key in self else default
        pts=np.zeros((133,3))
        pts[[5,6,11,12]]=[[70,30,1],[30,30,1],[70,70,1],[30,70,1]]
        obj=Restricted(landmarks=pts.tolist(),box=[10,10,90,90])
        local=dict(owners=[0],scores=[1],candidates=[dict(owner_index=0,box=[65,40,75,50])])
        cache=Restricted(size=[100,100],legacy={'q':local},objects=[obj])
        row=dict(id='q',options=['A. Right','B. Left'],question='Which hand?')
        body=SpatialQuerySpec('F_BODY','REL_CHIRALITY',None,())
        self.assertEqual(kinematic_2d_operator(row,[cache],body)[::2],(1,('clean',)))
        del cache['legacy']['q']
        cache['detections']={'cat':[0],'cup':[1]}
        cache['objects'].append(Restricted(box=[80,80,90,90]))
        for rel,opts in [('REL_LR',['left','right']),('REL_UD',['above','below'])]:
            row['options']=opts
            spec=SpatialQuerySpec('F_CAM',rel,'cat',('cup',))
            self.assertEqual(kinematic_2d_operator(row,[cache],spec)[0],1)
        for frame,rel in [('F_XVIEW','REL_XVIEW'),('F_ALLO','REL_LR'),('F_CAM','REL_CLOSER')]:
            self.assertEqual(kinematic_2d_operator(row,[],SpatialQuerySpec(frame,rel,None,())),
                             (None,0.,('requires_3d',)))

    def test_depth_swap_query_and_rays(self):
        from v3_s3_gpu_prep import modified
        row=dict(id='q',benchmark='3DSRBench',subset='multi_object_facing',question='Which object is the cat facing towards?',
                 options=['cup','dog'])
        frame=dict(objects=[{'p':[1.,0.,2.]},{'p':[2.,1.,4.]},{'p':[0.,1.,3.]}],
                   detections={'cup':[0],'dog':[1],'cat':[2]})
        out,applied,_=modified(row,frame,'depth_swap')
        self.assertTrue(applied)
        self.assertEqual([v['p'] for v in out['objects']],[[2.,0.,4.],[1.,.5,2.],[0.,1.,3.]])


class Guards(unittest.TestCase):
    def test_simplex_proposition(self):
        rng=np.random.default_rng(892)
        for n in (2,3,4):
            for _ in range(80):
                raw=rng.dirichlet(np.ones(n))
                y=int(raw.argmax())
                for geo,frame in [((y,.85,('clean',)),'F_BODY'),(((y+1)%n,.99,('multi_instance_ambiguous',)),'F_CAM'),
                                  ((None,0.,('missing_entity',)),'F_ALLO')]:
                    exit_slot=short_circuit(raw,geo,frame,.75)
                    self.assertEqual(exit_slot,y)
                    for dual in [rng.dirichlet(np.ones(n)),*np.eye(n)]:
                        for u in (1.,.5):
                            full=mask(raw,dual,geo,frame,2,.75,u)
                            np.testing.assert_array_equal(np.flatnonzero(full),[y])
                self.assertIsNone(short_circuit(raw,(None,0.,('missing_entity',)),'F_BODY',.75))

    def test_veto_edges(self):
        geo=(1,.9,('clean',))
        def active(raw,dual,u=1.):
            return mask(np.array(raw),np.array(dual),geo,'F_CAM',2,.75,u).tolist()
        self.assertEqual(active([.85,.15],[0,1]),[True,True])
        self.assertEqual(active([.85,.15],[0,1],.5),[False,True])
        self.assertEqual(active([.6,.4],[.7,.3],.5),[True,True])
        self.assertEqual(active([.51,.49],[.7,.3]),[False,True])

    def test_all_permutations(self):
        rng=np.random.default_rng(11)
        for n in (2,3,4):
            row=fixture(n)
            raw=rng.dirichlet(np.ones(n),n)
            aligned=rng.normal(size=(n,n))
            def logits(a):
                return np.stack([np.roll(v,-s) for s,v in enumerate(a)])
            d=features(row,raw,logits(aligned),(1,.8,('clean',)),4,.75)
            for perm in itertools.permutations(range(n)):
                p=list(perm)
                row2=dict(row,options=[row['options'][j] for j in p],proposal=p.index(0))
                d2=features(row2,raw[:,p],logits(aligned[:,p]),(p.index(1),.8,('clean',)),4,.75)
                for key in d.keys()-{'order'}:
                    np.testing.assert_allclose(d[key],d2[key],atol=1e-12,rtol=0)

    def test_fair_initialization_gradients_and_lazy_callbacks(self):
        row=fixture()
        raw=np.tile([.8,.1,.1],(3,1))
        logits=np.eye(3)
        soft=dict(row,id='soft',margin=.2,kind='depth_swap')
        bundle=([row,soft],{'q':raw,'soft':raw},{k:{'logits':logits} for k in ('q','soft')},
                {'q':(None,0.,('requires_3d',)),'soft':(1,.2,('narrow_wedge',))},{})
        d=datasets(bundle,4,[.75])[.75]
        nets=[]
        for method in ('CE','RL'):
            torch.manual_seed(123)
            net=Policy(d)
            loss=objective(net,d,torch.tensor([2,0]),method,.12)
            loss.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
            self.assertGreater(net.route[-1].bias.grad.abs().sum().item(),0)
            for head in net.heads:
                self.assertGreater(head[-1].weight.grad.abs().sum().item(),0)
            nets.append(net)
        for p,q in zip(nets[0].parameters(),nets[1].parameters()):
            self.assertTrue(torch.equal(p,q))
        with torch.no_grad():
            nets[0].route[-1].weight.zero_()
            nets[0].route[-1].bias.copy_(torch.tensor([0,0,5]))
        def forbidden():
            self.fail('unnecessary expert called')
        result=route_question(nets[0],row,raw,4,.75,0,forbidden,lambda:(0,.99,('clean',)),forbidden)
        self.assertEqual(result,(0,2,True,60))
        full=route_question(nets[0],row,raw,4,.75,0,forbidden,lambda:(0,.99,('clean',)),lambda:logits,False)
        self.assertEqual(full,(0,2,False,100))

    def test_published_population_equivalence(self):
        from v3_s3_symguard_rl import MODELS,REPORT,SEEDS
        if not (REPORT/'seal.json').exists():
            self.skipTest('S3 predictions have not yet been sealed')
        seal=json.loads((REPORT/'seal.json').read_bytes())
        run=Path(seal['run'])
        if not run.exists():
            self.skipTest('full matrices require the indexed NAS run')
        self.assertIs(seal['heldout_gold_opened'],False)
        for model in MODELS:
            for seed in SEEDS:
                for name,size in [('oof',4322),('blind',9905+2224+2100)]:
                    path=run/'policies'/model/str(seed)/(name+'.npz')
                    with np.load(path) as result:
                        early=result['SymGuard-RL-Balanced']
                        full=result['SymGuard-RL-Balanced-NoEarlyExit']
                        self.assertEqual(len(early),size)
                        np.testing.assert_array_equal(early[:,:2],full[:,:2])
                        np.testing.assert_array_equal(full[:,3]-early[:,3],40*early[:,2])

    def test_gold_gate_requires_complete_blind_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for flag in (True,False):
                (p/'seal.json').write_text(json.dumps(dict(heldout_gold_opened=flag,dev_gold_opened=False,
                        official=9905,dev_extra=2224,external_extra=2100,run=tmp,files={})))
                with self.assertRaises(ValueError):
                    require_seal(p,p)
