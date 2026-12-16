"""Offline S1 regressions using known pose geometry, public questions and synthetic observations."""
import math
import unittest

from mirrorframe.orient_3d_local import fuse_pose_orientation


class FusionTests(unittest.TestCase):
    def fuse(self, angle, dx, noise, concentration=50.):
        points = {}
        for joint in ('hip', 'shoulder'):
            points['left_'+joint] = dict(x=dx/2, z=30., score=.94)
            points['right_'+joint] = dict(x=-dx/2, z=30.2, score=.91)
        oa = dict(mu_oa=math.radians(angle), kappa_oa=concentration, sigma_theta_oa=concentration**-.5)
        return fuse_pose_orientation(oa, points, 'human', noise)

    def test_frontal_depth_noise(self):
        for noise in (.255, None):
            self.assertGreater(math.cos(self.fuse(14, .06, noise, .25)['mu_fuse']), .9)

    def test_antipodal_high_concentration(self):
        for angle, dx, sign in [(185, .35, 1), (5, -.35, -1)]:
            self.assertGreater(sign*math.cos(self.fuse(angle, dx, .255)['mu_fuse']), .9)


class PublicGrammarTests(unittest.TestCase):
    def test_whitelist(self):
        from mirrorframe.spatial_grammar_v3 import parse_spatial_query
        class PublicOnly(dict):
            def __getitem__(self, key):
                if key not in {'benchmark','question','options','subset'}:
                    raise AssertionError(key)
                return super().__getitem__(key)
            def get(self,*args):
                raise AssertionError(args)
        row = PublicOnly(benchmark='COMFORT',subset='addressee',question="From the woman's viewpoint, is the bicycle behind the car?",
                         options=['Yes','No'],answer='sentinel')
        spec = parse_spatial_query(row)
        self.assertEqual((spec.ref_entity,spec.target_entities),('woman',('bicycle','car')))
        self.assertEqual((spec.frame,spec.relation),('F_ALLO','REL_VIS'))

    def test_frames(self):
        from mirrorframe.spatial_grammar_v3 import parse_spatial_query
        for bench,sub,q,frame in [
                ('P5-312','screen','On which side is the hand?','F_CAM'),
                ('public','','On which side of the image is the raised hand?','F_CAM'),
                ('public','','Which hand of the man on the left side of the image holds the cup?','F_BODY'),
                ('public','',"From the viewer's perspective, is the cup to the left of the plate?",'F_CAM'),
                ('MirrorQA','dev','Which hand is raised?','F_BODY'),
                ('BLINK','Multi-view_Reasoning','Is the camera moving left?','F_XVIEW'),
                ('3DSRBench','orientation_on_the_left',"If I stand at the white dog's position facing where it is facing, is the cat on the left or right of me?",'F_ALLO')]:
            spec = parse_spatial_query(dict(question=q, options=['left','right'],benchmark=bench,subset=sub))
            self.assertEqual(spec.frame,frame)
            if bench=='3DSRBench':
                self.assertEqual((spec.ref_entity,spec.target_entities),('white dog',('cat',)))


def observed(p, sigma=.1, angle=0., fused=0.):
    return dict(p=p,sigma_p=[sigma]*3,oa=dict(azimuth_deg=angle,mu_oa=math.radians(angle),sigma_theta_oa=.15),
                fusion=dict(mu_fuse=fused,sigma_theta=.15),box=[10,10,50,60],score=.95,landmarks=[])


class LayoutTests(unittest.TestCase):
    def fixture(self):
        row = dict(id='u',benchmark='3DSRBench',subset='orientation_on_the_left',
                   question="If I stand at the dog's position facing where it is facing, is the cup on the left or right of me?",
                   options=['on the left','on the right'])
        cache = dict(objects=[observed([0,0,4]),observed([1,0,4])],
                     detections={'dog':[0],'cup':[1]},legacy={})
        return row,cache

    def test_binary_and_three_zone(self):
        import numpy as np
        from mirrorframe.up_sympl_layout import render_layout
        row,cache = self.fixture()
        det = render_layout(row,[cache],'SymPL-Det')
        self.assertEqual(det.image.size,(512,512))
        self.assertEqual(det.image.getpixel((40,100)),(255,238,0))
        self.assertEqual(det.image.getpixel((470,100)),(0,0,0))
        up = render_layout(row,[cache])
        pixels = np.asarray(up.image)
        self.assertTrue(np.any(np.all(pixels==[97,91,63],axis=2)))
        self.assertEqual(up.geometric_index,0)
        self.assertGreater(up.m_proj,.9)

    def test_raw_angle_isolation(self):
        from mirrorframe.up_sympl_layout import render_layout
        row,cache = self.fixture()
        original = render_layout(row,[cache],'SymPL-Det')
        cache['objects'][0]['fusion']['mu_fuse'] = math.pi
        self.assertEqual(original.image.tobytes(),render_layout(row,[cache],'SymPL-Det').image.tobytes())
        self.assertEqual(render_layout(row,[cache]).geometric_index,1)

    def test_monotonic_and_missing(self):
        from mirrorframe.up_sympl_layout import render_layout
        row,cache = self.fixture()
        first = render_layout(row,[cache])
        cache['objects'][1]['sigma_p'] = [2.]*3
        self.assertLess(render_layout(row,[cache]).m_proj,first.m_proj)
        cache['detections']['cup'] = []
        missing = render_layout(row,[cache])
        self.assertIn('missing_entity',missing.flags)
        self.assertEqual(missing.m_proj,0)

    def test_circular_closer(self):
        from mirrorframe.up_sympl_layout import render_layout
        row = dict(id='x',question='Which is closer to the table, the cup or the chair?', options=['cup','chair'],
                   benchmark='3DSRBench',subset='multi_object_closer_to')
        cache = dict(legacy={},objects=[observed([0,0,4]),observed([.5,0,4]),observed([2.,0,4])],
                     detections={'table':[0],'cup':[1],'chair':[2]})
        result = render_layout(row,[cache])
        self.assertEqual(result.geometric_index,0)
        self.assertEqual(result.options,('blue dot','red dot'))
        self.assertNotIn('table',result.question)

    def test_xview_wrap(self):
        from mirrorframe.up_sympl_layout import render_layout
        row = dict(id='x',question='Is the camera moving left or right?',options=['left','right'],
                   benchmark='BLINK',subset='Multi-view_Reasoning')
        caches = [dict(legacy={},objects=[observed([0,0,4],angle=a,fused=math.radians(a))],
                       detections={'table':[0]}) for a in (350,10)]
        self.assertEqual(render_layout(row,caches).geometric_index,1)


class ProtocolTests(unittest.TestCase):
    def test_public_freeze_ignores_gold_paths_and_expands_exclusions(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        import v3_s1_extract_and_baseline as s1
        accessed = []
        def fixture(path,sha):
            name = Path(path).name
            accessed.append(name)
            if name=='seal.json':
                return json.dumps(dict(reports={'readiness.json':'s'},manifests={
                    'public_inputs/x.jsonl':'public','sealed_gold/private.jsonl':'private'})).encode()
            if name=='readiness.json':
                return json.dumps(dict(mirrorqa_train_overlap={'bench':dict(
                    exclude_ids=['bad','paired'],remaining_train_pixel_count_after_exclusions=0)})).encode()
            if name=='x.jsonl':
                return b'{"id":"bad"}\n{"id":"paired"}\n{"id":"keep"}\n'
            raise AssertionError(path)
        with patch.object(s1,'checked',side_effect=fixture):
            self.assertEqual(s1.inputs(),[{'id':'keep'}])
        self.assertNotIn('private.jsonl',accessed)

    def test_body_topology_and_ambiguity(self):
        from mirrorframe.up_sympl_layout import render_layout
        row = dict(benchmark='MirrorQA',id='q',subset='dev',question='Which hand is raised?',options=['Left','Right'])
        obj = observed([0,0,5])
        obj.update(category='human',landmarks=[[14+i,18+2*i,.95] for i in range(17)])
        local = dict(owners=[0],scores=[2.],candidates=[dict(box=[16,20,20,25],owner_index=0,anatomy='left',joints=[9])])
        cache = dict(legacy={'q':local},objects=[obj],detections={},f_px=200,size=[80,90])
        before = render_layout(row,[cache],'SymPL-Det')
        up = render_layout(row,[cache])
        self.assertEqual(up.geometric_index,0)
        self.assertNotEqual(up.image.tobytes(),before.image.tobytes())
        obj['landmarks'][9] = [36,22,.9]
        self.assertNotEqual(up.image.tobytes(),render_layout(row,[cache]).image.tobytes())
        self.assertEqual(before.image.tobytes(),render_layout(row,[cache],'SymPL-Det').image.tobytes())

    def test_ambiguous_instances_zero_margin(self):
        from mirrorframe.up_sympl_layout import render_layout
        row,cache = LayoutTests().fixture()
        cache['objects'].append(observed([-1.,0,4]))
        cache['detections']['cup'].append(2)
        result = render_layout(row,[cache])
        self.assertIn('multi_instance_ambiguous',result.flags)
        self.assertEqual(result.m_proj,0)


class RecountTests(unittest.TestCase):
    def test_aligned_rotations(self):
        from v3_s1_recount import audit_output
        r = dict(probabilities=[[.75,.25],[.45,.55]],rotations=[0,1],prediction=0)
        audit_output(r,2)
        with self.assertRaises(ValueError):
            audit_output(dict(r,prediction=1),2)
        with self.assertRaises(ValueError):
            audit_output(dict(r,rotations=[0,0]),2)

    def test_box_derived_reference(self):
        from v3_s1_recount import derived_answer
        b = dict(size=[100,100],owner=[45,70,55,80],target=[70,45,80,55])
        self.assertEqual(derived_answer(b,'Dev-Screen'),1)
        self.assertEqual(derived_answer(b,'Dev-Allo'),0)
        self.assertIsNone(derived_answer(dict(b,target=[45,45,55,55]),'Dev-Screen'))


class FacingGeometryTests(unittest.TestCase):
    def test_alignment_is_independent_of_target_range(self):
        from mirrorframe.up_sympl_layout import render_layout
        row = dict(id='u',benchmark='3DSRBench',subset='multi_object_facing',
                   question='Which object is the dog facing towards, the cup or the desk?',options=['cup','desk'])
        cache = dict(legacy={},detections={'dog':[0],'cup':[1],'desk':[2]},
                     objects=[observed([0,0,30]),observed([0,0,3]),observed([1,0,29])])
        for mode in ('SymPL-Det','UP-SymPL'):
            self.assertEqual(render_layout(row,[cache],mode).geometric_index,0)
        cache['objects'][1]['p'] = [0,0,29.9]
        for mode in ('SymPL-Det','UP-SymPL'):
            self.assertEqual(render_layout(row,[cache],mode).geometric_index,0)


class BlindGateTests(unittest.TestCase):
    def test_modified_blind_seal_stops_before_label_access(self):
        import tempfile
        from pathlib import Path
        from v3_s1_recount import dev_gold
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'blind').mkdir()
            (root/'blind/seal.json').write_text('{"files":{}}')
            (root/'blind_seal.json').write_text('{"files":{"changed":"digest"}}')
            # No label file is present. The seal failure must be the first error.
            with self.assertRaisesRegex(ValueError,'digest mismatch'):
                dev_gold(root,root,{'dev-example'})


class ImageCacheTests(unittest.TestCase):
    def test_distinct_encodings_share_one_depth_forward(self):
        import hashlib
        import io
        import json
        import os
        from pathlib import Path
        import tempfile
        from unittest.mock import Mock,patch
        import numpy as np
        from PIL import Image
        import v3_s1_perception as perception
        from v3_s1_extract_and_baseline import save_new
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run,report = root/'run',root/'report'
            run.mkdir()
            report.mkdir()
            rows, rgb = [],{}
            for fmt in ('PNG','BMP'):
                stream = io.BytesIO()
                Image.new('RGB',(10,10),'red').save(stream,fmt)
                data = stream.getvalue()
                key = hashlib.sha256(data).hexdigest()
                (root/key).write_bytes(data)
                rgb[key] = 'shared-rgb'
                rows.append(dict(id=fmt,benchmark='BLINK',subset='Spatial_Relation',image=key,image_sha256=key,
                                 extra_images=[],question='Is the cat above the dog?',options=['yes','no']))
            save_new(run/'pixel_index.json',rgb)
            sha = save_new(report/'protocol_eval_v3.json',dict(ids=['BMP','PNG']))
            save_new(report/'protocol.json',dict(ordered_manifest_sha256=sha))
            depth = Mock(return_value=dict(depth=np.ones((10,10)),f_px=5.))
            locator = Mock()
            locator.detect.return_value = []
            with patch.object(perception,'ASSETS',root),patch.object(perception,'inputs',return_value=rows), \
                 patch.object(perception,'historical',return_value={}),patch('v3_s1_recount.pixels'), \
                 patch.object(perception,'stack',return_value=(depth,None,locator,None)), \
                 patch.object(perception.torch.cuda,'get_device_name',return_value='fixture'), \
                 patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'fixture'}):
                perception.extract(run,report)
            self.assertEqual(depth.call_count,1)
            self.assertEqual(len(list((run/'geometry').glob('*/*.npz'))),1)
            entries = json.loads((run/'geometry_seal.json').read_bytes())
            self.assertEqual(set(entries),set(rgb))
            self.assertEqual({v['key'] for v in entries.values()},{min(rgb)})

    def test_posture_category_uses_the_referenced_noun(self):
        from v3_s1_perception import pose_category
        for name,expected in [('teddy bear','object'),('baseball batter','human'),
                              ('red hat of the person','object'),('horse in the field','animal')]:
            self.assertEqual(pose_category(name),expected)
