"""Exercise S3d question routing, geometry, reflection and scoring invariants.

Use unittest discovery with src:scripts. Small constructed examples exercise
failure accounting and matched interventions without loading model weights.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mirrorframe import body_geometry_v4 as body
from mirrorframe.scene_queries_v4 import Scene,parse
from mirrorframe.entity_binding_v4 import bind,requested
from mirrorframe.scene_geometry_v4 import decide,disparity,replay,unproject
from v4_s3_population import write
from v4_s3_replay import SCOPE_SHA
from v4_s3d_detect import caption,select
from v4_s3d_circular import rotation
from v4_s3d_verify import records,verify
from v4_s3d_heading import bounds,read_rows
from v4_s3d_replay import combine
from v4_s3d_body_score import mirror


def obj(x=50,y=50,z=1,az=0,score=.8):
    return dict(box=[x-5,y-5,x+5,y+5],disparity=z,angles=[az,0],score=score)


class Questions(unittest.TestCase):
    def test_query_order(self):
        text = 'Consider the real-world 3D locations of the objects. Which is closer to the van, the chair or the dog?'
        for choices in [['chair','dog'],['dog','chair']]:
            self.assertEqual(parse(text,choices),Scene('distance',('van','chair','dog')))
        with self.assertRaises(ValueError):
            parse('where?',[])

    def test_group_references(self):
        q = parse('Are the sofas all facing same or similar directions, or very different directions?',[])
        self.assertEqual(q.actors, ('sofas','sofas'))
        self.assertEqual(q.vocabulary,('sofas',))

    def test_intervention(self):
        q = parse("If I stand at the boy’s position facing where it is facing, is the dog on the left or right of me?",[])
        self.assertEqual(q,Scene('lateral',('boy','dog')))
        self.assertEqual(parse('Which side of the person is facing the camera?',[]).task,'view')
        self.assertEqual(parse('Which side of the person is facing the bus?',[]).task,'side')

    def test_spans(self):
        text,spans = caption(['blue dog','sign.','man'])
        self.assertEqual([text[a:b] for a,b in spans],['blue dog','sign','man'])
        with self.assertRaises(ValueError):
            caption(['??'])

    def test_rotation(self):
        q = dict(options=list('abcd'))
        self.assertEqual(rotation(q,list('dabc')),[3,0,1,2])
        with self.assertRaises(ValueError):
            rotation(q,list('adbc'))
        with self.assertRaises(ValueError):
            rotation(q,list('abce'))


class Binding(unittest.TestCase):
    def test_filter_duplicates(self):
        boxes = np.array([obj(x)['box'] for x in [10,10,25,33]])
        out = select(boxes,np.array([.3,.8,.2,.07]))
        self.assertEqual([v['score'] for v in out],[.8,.2])

    def test_assignment(self):
        det = dict(a=[obj(),obj(25,score=.2)],b=[obj(),obj(75,score=.6)])
        self.assertEqual(bind(['a','b'],det),(0,1))
        self.assertEqual(bind(['a','b'],det,False),(0,0))
        self.assertEqual(bind(['a','a'],det),(0,1))
        self.assertIsNone(bind(['a','b'],dict(a=[obj()],b=[])))

    def test_remeasure(self):
        det = dict(a=[obj()],b=[obj(),obj(70,score=.5)])
        q = dict(task='parallel',actors=['a','b'])
        self.assertEqual(requested([q],det),[('a',0),('b',0),('b',1)])
        scene = dict(key='k',detections=det,size=[100,100])
        angles = {('k','a',0):dict(bounds=[0,0,2,2],angles=[0,0])}
        with self.assertRaises(ValueError):
            combine(scene,[q],angles,None)

    def test_missing_or_collision(self):
        for b,reason in [([obj()],'collision'),([],'missing')]:
            out = replay(Scene('front',('a','b')),dict(detections=dict(a=[obj()],b=b),size=[100,100],scale=1))
            self.assertEqual(out['joint']['reason'],reason)
            self.assertIsNone(out['joint']['answer'])

    def test_square(self):
        x,y,r,b = bounds([20,30,24,51])
        self.assertEqual(r-x,b-y)
        self.assertGreater(b-y,21)


class Geometry(unittest.TestCase):
    def run_case(self,task,objects,condition='',mode='joint'):
        q = Scene(task,tuple('abc'[:len(objects)]),condition)
        return decide(q,objects,[100,100],1.,mode)[0]

    def test_sign(self):
        self.assertEqual(self.run_case('lateral',[obj(),obj(75)]),'on the left')
        self.assertEqual(self.run_case('lateral',[obj(),obj(75)],mode='camera'),'on the right')
        self.assertEqual(self.run_case('front',[obj(),obj(75,z=2)]),'in front of')
        self.assertEqual(self.run_case('front',[obj(),obj(75,z=2)],mode='reversed'),'behind')

    def test_four_sides(self):
        for az,name in [(0,'front'),(90,'left'),(180,'back'),(270,'right')]:
            self.assertEqual(self.run_case('view',[obj(az=az)]),name)
        self.assertEqual(self.run_case('side',[obj(),obj(75)]),'left')
        self.assertIsNone(self.run_case('view',[obj(az=45)]))

    def test_parallel_and_facing(self):
        self.assertEqual(self.run_case('facing',[obj(),obj(z=2),obj(z=.5)]),'b')
        self.assertEqual(self.run_case('parallel',[obj(),obj(az=180)]),'parallel')
        self.assertEqual(self.run_case('similar',[obj(),obj(az=180)]),'very different directions')
        self.assertEqual(self.run_case('parallel',[obj(),obj(az=90)]),'perpendicular')

    def test_above(self):
        self.assertEqual(self.run_case('vertical',[obj(y=20),obj()],'above'),'yes')
        self.assertEqual(self.run_case('vertical',[obj(10,20),obj()],'above'),'no')
        self.assertEqual(self.run_case('vertical',[obj(y=80),obj()],'underneath'),'yes')

    def test_location_distance(self):
        self.assertEqual(self.run_case('depth',[obj(z=.6),obj()],'closer to'),'b')
        self.assertEqual(self.run_case('height',[obj(y=20),obj()],'lower'),'b')
        self.assertEqual(self.run_case('distance',[obj(),obj(80),obj(60)]),'c')
        self.assertEqual(self.run_case('near',[obj(),obj(60)]),'next to each other')
        self.assertEqual(self.run_case('near',[obj(),obj(95)]),'far away from each other')

    def test_scale_invariance(self):
        box = obj()['box']
        a = unproject(box,[100,100],2.,3.,'joint')
        b = unproject(box,[100,100],4.,6.,'joint')
        np.testing.assert_allclose(a,b)
        self.assertIsNone(unproject(box,[100,100],None,1,'joint'))
        self.assertIsNone(self.run_case('lateral',[obj(),obj()]))
        self.assertIsNone(self.run_case('view',[obj(az=0)],mode='horizontal'))

    def test_depth_sampling(self):
        d = np.ones((20,20))
        d[8:12,8:12] = 4
        self.assertEqual(disparity([25,25,75,75],(100,100),d),4)
        self.assertIsNone(disparity([0,0,0,0],(100,100),d))


class Body(unittest.TestCase):
    labels = ['A. Left','B.Right']
    def test_part_before_context(self):
        q = body.parse('Which hand is the girl using to feed the horse?',self.labels)
        self.assertEqual((q.species,q.part,q.rule),('human','hand','patch'))
        self.assertEqual(body.option('C. Left rear'),'left hind')

    def test_affine_crop_and_text(self):
        q = 'Which leg of the man on the right is raised?'
        a,b = [body.parse(s,self.labels) for s in (q,body.swap(q))]
        self.assertEqual(body.swap(body.swap(q)),q)
        self.assertEqual(body.region(a,(100,80)),[34,0,100,80])
        self.assertEqual(body.region(b,(100,80)),[0,0,66,80])

    def test_body_vs_screen(self):
        q = body.parse('Which hand of the girl is raised?',self.labels)
        pts = np.zeros((133,3))
        pts[9],pts[10] = [80,20,.9],[20,80,.95]
        items = body.candidates(q,pts,(100,100))
        self.assertEqual(body.decide(q,items,(100,100),'geometry'),'left')
        self.assertEqual(body.decide(q,items,(100,100),'screen'),'right')
        self.assertEqual(body.decide(q,items,(100,100),'confidence'),'right')

    def test_visible_and_hidden(self):
        q = body.parse('Only one eye of the owl is shown. Which eye is not shown?',self.labels)
        self.assertEqual(q.species,'animal')
        pts = np.zeros((17,3))
        pts[:2] = [[3,15,.7],[30,15,.1]]
        self.assertEqual(body.decide(q,body.candidates(q,pts,(50,50)),(50,50),'hybrid'),'right')

    def test_animal_hind(self):
        opts = ['A. Left front','B. Right front','C. Left rear','D. Right rear']
        q = body.parse('Which hind hoof is raised?',reversed(opts))
        pts = np.zeros((17,3))
        pts[7],pts[13],pts[16] = [30,1,.95],[30,13,.7],[10,45,.8]
        items = body.candidates(q,pts,(50,50))
        self.assertEqual(len(items),2)
        self.assertEqual(body.decide(q,items,(50,50),'hybrid'),'left hind')
        self.assertIsNone(body.decide(q,[],(50,50),'hybrid'))

    def test_joint_success(self):
        from v4_s3d_patch import METHODS
        ids = ['x','y']
        index = {i:dict(group=i) for i in ids}
        p = {i:dict.fromkeys(METHODS,0) for i in ids}
        r = {i:dict.fromkeys(METHODS,0 if i=='x' else -1) for i in ids}
        stats = mirror(ids,index,p,r,dict(x=0,y=0))['hybrid']
        self.assertEqual((stats['n'],stats['both_available'],stats['both_correct']),(2,1,1))


class Provenance(unittest.TestCase):
    def test_duplicate_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'a'
            p.write_text('{"uid":"1"}\n'*2)
            with self.assertRaises(ValueError):
                records(p,['1'])

    def test_missing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            pin = write(p/'protocol.json',dict(scope=SCOPE_SHA,evidence_verified=False,code={}))
            write(p/'seal.json',dict(protocol=pin,files={}))
            with self.assertRaises(ValueError):
                verify(p,[])

    def test_stopped_before_seal(self):
        from v4_s3d_detect import WORKERS
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for i in range(WORKERS):
                (p/f'detections-{i}.jsonl').write_text('{"key":"x"}' if not i else '')
            with self.assertRaises(ValueError):
                list(read_rows(p,['x'],None))


class AnswerControls(unittest.TestCase):
    def test_answer_tag(self):
        from v4_s3d_direct_score import decode
        names = ['top left','top right']
        self.assertEqual(decode('analysis\n<answer> B </answer>',names),1)
        self.assertEqual(decode('<answer> Top   Left </answer>',names),0)
        for reply in ('C','<answer>C</answer>', '<answer>A</answer> <answer>B</answer>',
                      '<answer>A</answer> or B','<answer>A or B</answer>','<answer></answer>'):
            self.assertEqual(decode(reply,names),-1)
        self.assertEqual(decode('<answer>top left</answer>',names[:1]*2),-1)

    def test_permutation_unwind(self):
        from v4_s3d_direct_score import extract,stats
        q = {'id':dict(options=['A. left','B. right'])}
        jobs = [(dict(uid='id',turn=i,perm=p),None,None) for i,p in enumerate(([0,1],[1,0]))]
        rows = [dict(job=j,batch_start=0,batch_seconds=2.,tokens=4,reply='<answer>A</answer>')
                for j,_,_ in jobs]
        a = extract(rows,jobs,q)
        self.assertEqual(a['id'],[0,1])
        self.assertEqual(stats(['id'],a,{'id':0},False)['circular_correct'],0)
        self.assertNotIn('circular_correct',stats(['id'],{'id':[0]},{'id':0},True))
        rows[1]['reply'] = '<answer>B</answer>'
        self.assertEqual(stats(['id'],extract(rows,jobs,q),{'id':0},False)['circular_correct'],1)
        with self.assertRaises(ValueError):
            extract(rows[:1],jobs,q)
        with self.assertRaises(ValueError):
            extract(rows[::-1],jobs,q)

    def test_specialist_messages(self):
        from v4_s3d_specialist import prompt,options,rotations
        from v4_s3d_direct import messages
        q = dict(options=['A. yes','B. no'],question='visible?',gold='SECRET')
        text = prompt(q['question'],options(q,[1,0]))
        self.assertIn('A. no\nB. yes',text)
        self.assertNotIn('SECRET',text)
        chat = messages('SYS',text,2)
        self.assertEqual([m['type'] for m in chat[1]['content']],['image','image','text'])
        self.assertEqual(rotations(4)[2],[2,3,0,1])
        with self.assertRaises(ValueError):
            options(q,[1,1])

    def test_inverse_screen_keeps_limb(self):
        from v4_s3d_identity import components,reverse
        labels = ['right hind','left front','right front','left hind']
        self.assertEqual(reverse(labels,-1),-1)
        self.assertEqual(reverse(labels,0),3)
        self.assertEqual(components(labels,0,3),'limb_only')
        self.assertEqual(components(labels,1,3),'side_only')
        self.assertEqual(components(labels,-1,3),'invalid')

    def test_coverage_decomposition(self):
        from v4_s3d_attribution import attribute,controls
        row = dict(joint=-1,independent=1)
        self.assertEqual(controls(row,['dog','dog'])['repeat_only'],-1)
        self.assertEqual(controls(row,['dog','cat'])['repeat_only'],1)
        self.assertEqual(controls(row,['dog','dog'])['rescue'],1)
        self.assertEqual(attribute(-1,1,1),'lost_correct')
        self.assertEqual(attribute(1,-1,1),'added_correct')
        self.assertEqual(attribute(1,0,1),'fix')
        self.assertEqual(attribute(1,0,2),'different_wrong')

    def test_zero_median_fallback(self):
        from v4_s3d_depth_check import positive_scale
        self.assertEqual(positive_scale(np.array([0,0,0,2,4])),3)
        for field in ([0,0,0],[0,2,3],[np.nan,0,2],[-1,0,2]):
            with self.assertRaises(ValueError):
                positive_scale(np.array(field))

    def test_camera_coordinates_with_ground_projection(self):
        from v4_s3d_canvas import geometry,labels,measure
        scene = dict(size=[100,100],scale=1.,detections=dict(a=[obj()],b=[obj(75)]))
        q = Scene('lateral',('a','b'))
        r,obs = geometry(q,scene)
        self.assertEqual(r['answer'],'on the left')
        self.assertGreater(obs[1]['p'][0],obs[0]['p'][0])
        self.assertEqual(labels(Scene('facing',('a','z','m'))),('z','m'))
        scene['detections']['a'] = []
        row,image = measure(None,q,scene)
        self.assertEqual(row['failure'],'missing')
        self.assertIsNone(image)

    def test_pinned_specialist_source(self):
        from types import SimpleNamespace
        from v4_s3d_direct import verify_backend
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'__init__.py'
            f.write_text('# other implementation')
            with self.assertRaises(ValueError):
                verify_backend(SimpleNamespace(__file__=str(f),__version__='4.49.0.dev0'))

    def test_one_example_budget(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        from v4_s3d_direct import generation
        net,processor = Mock(),Mock()
        class Batch(dict):
            input_ids = torch.tensor([[3,4]])
        processor.return_value.to.return_value = Batch()
        processor.tokenizer = SimpleNamespace(pad_token_id=0)
        processor.batch_decode.return_value = ['sample']
        net.generate.return_value = torch.tensor([[3,4,5,0]])
        for short,limit in ((True,128),(False,512)):
            result = generation(net,processor,'sys',[(None,'q',[None])],short)
            self.assertEqual(result,[('sample',1)])
            self.assertEqual(net.generate.call_args.kwargs['max_new_tokens'],limit)
