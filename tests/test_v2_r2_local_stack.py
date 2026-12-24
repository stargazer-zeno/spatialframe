"""Check R2 flip anatomy, anonymous crops and abstention with synthetic public inputs."""
import unittest
from PIL import Image
from mirrorframe.animal_pose_local import FLIP, LIMBS
from mirrorframe.local_selector_v2 import choose, view


class LocalStackTest(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(tuple(FLIP[i] for i in FLIP),tuple(range(17)))
        for end in ('front','hind'):
            self.assertEqual(tuple(FLIP[i] for i in LIMBS['left_'+end]), LIMBS['right_'+end])

    def test_crop(self):
        image = Image.new('RGB',(100,100))
        crop = view(image,[20,20,60,60],[40,40,50,50])
        self.assertEqual(crop.size,(60,60))
        self.assertEqual(crop.getpixel((10,10)),(39,128,227))
        self.assertEqual(crop.getpixel((30,30)),(255,153,0))
        self.assertEqual(image.getbbox(),None)

    def test_abstention(self):
        self.assertIsNone(choose([],1,.5))
        self.assertIsNone(choose([.9],1,.5))
        self.assertIsNone(choose([3,3.1],1,.5))
        self.assertEqual(choose([2,3],1,.5),1)
        self.assertIsNone(choose([float('nan')],1,.5))

    def test_incomplete_run_cannot_grade(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from v2_r2_evaluate import grade
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError) as caught:
            grade(Path(tmp))
        self.assertEqual(Path(caught.exception.filename).name,'seal.json')

    def test_binary_ids_from_local_tokenizer(self):
        from transformers import AutoTokenizer
        from pathlib import Path
        import os
        configured = os.environ.get('SPATIALFRAME_QWEN9_TOKENIZER')
        path = Path(configured or '/root/nas/model/Qwen3.5-9B')
        if configured or path.is_dir():
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            yes, no = (tok.encode(x,add_special_tokens=False) for x in ('Yes','No'))
            self.assertEqual((len(yes),len(no)),(1,1))
            self.assertNotEqual(yes,no)

    def test_interrogative_noun_phrase(self):
        from v2_r2_collect import target_part
        for question,part in [
            ("Which hoof of the rhino is ahead of its leg?", "foot"),
            ("Which of the black bear’s front hooves is raised?", "foot"),
            ("Which hindlimb is next to the hoof?", "leg"),
            ("Only one eye is visible. Which ear is behind its leg?", "ear"),
            ("Which eye is hidden?", "eye"),
            ("Which of the rhinoceros' hind hooves is farthest back?", "foot"),
            ("Which of the bowlers' feet is raised?", "foot"),
            ("Which of its eyes is not shown?", "eye"),
            ("Which of the four limbs of the gibbon is bent?", "leg"),
            ("Which wrist is by the man's knee?", "wrist"),
            ("Which side of the picture contains a paw?", "hand")]:
            self.assertEqual(target_part(dict(question=question,part='hand')),part)

    def test_owner_distance(self):
        from mirrorframe.animal_pose_local import annotate_candidates
        c = dict(origin='dino_part',owner_index=1,box=[0,0,2,2])
        pts = [[1,1,.8],[11,1,.8]]+[[0,0,0]]*15
        annotate_candidates([c],'ear',[{},dict(landmarks=pts)])
        self.assertEqual(c.pop('anatomy'),'left')
        pts[1][2]=.19
        annotate_candidates([c],'ear',[{},dict(landmarks=pts)])
        self.assertNotIn('anatomy',c)
        pts[1]=pts[0]
        annotate_candidates([c],'ear',[{},dict(landmarks=pts)])
        self.assertNotIn('anatomy',c)
        points=[[11,1]]*11
        points[9]=[1,1]
        annotate_candidates([c],'hand',[{},dict(raw_pose=dict(points=points,scores=[1]*11))])
        self.assertEqual(c['anatomy'],'left')
        self.assertGreater(c['margin'],0)

    def test_fit_cost_of_overriding_fallback(self):
        from v2_r2_calibrate import fit
        rows = [([0],1,1,3)]*6+[([0],1,0,3)]*4+[([3],1,1,0)]
        cut = fit(rows)
        self.assertGreater(cut['accept'],0)
        self.assertEqual(cut['net_seed_hits'],3)
        self.assertEqual(cut['adopted'],1)

    def test_resume_torn_tail(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from v2_r2_collect import prefix
        row = dict(id='i',question='q',image_sha256='h')
        line = json.dumps(dict(id='i',public_question='q',image_sha256='h')).encode()+b'\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'observations.jsonl'
            path.write_bytes(line+b'{"id"')
            self.assertEqual(prefix(path,[row]),1)
            self.assertEqual(path.read_bytes(),line)
            with self.assertRaises(ValueError):
                prefix(path,[dict(row,id='j')])

    def test_pipeline_reuses_models_across_splits_and_seeds(self):
        import json
        from contextlib import ExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        import v2_r2_gpu_pipeline as pipe

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            run = Path(tmp)
            probe = run/'probe/train'
            probe.mkdir(parents=True)
            (probe/'observations.jsonl').write_text(''.join(
                json.dumps(dict(scores=[1],observation_seconds=1))+'\n' for _ in range(2)))
            for name,value in [('device_count',1),('get_device_name','device'),
                               ('max_memory_allocated',0),('empty_cache',None)]:
                stack.enter_context(patch.object(pipe.torch.cuda,name,return_value=value))
            def mock(name,**kwargs):
                return stack.enter_context(patch.object(pipe,name,**kwargs))
            mock('bind')
            tool_stack = object()
            load_stack = mock('load_stack',return_value=tool_stack)
            observe = mock('collect')
            mock('read',return_value=[])
            mock('originals',return_value={})
            calibrate = mock('calibrate')
            base = mock('Selector',side_effect=lambda path:SimpleNamespace(proc=object()))
            adapters = mock('load_adapter',side_effect=lambda local,size,seed,model:
                            (object() if model is None else model,seed))
            forward = mock('forward')
            pipe.pipeline(run)
            load_stack.assert_called_once()
            self.assertEqual(observe.call_count,4)
            self.assertIs(observe.call_args_list[0].args[-1],tool_stack)
            self.assertTrue(all(c.kwargs['stack'] is tool_stack for c in observe.call_args_list[1:]))
            calibrate.assert_called_once()
            self.assertEqual([c.args[0].name for c in base.call_args_list],['Qwen3.5-4B','Qwen3.5-9B'])
            self.assertEqual([c.args[3] is None for c in adapters.call_args_list],[True,False,False]*2)
            self.assertEqual([c.args[1:4] for c in forward.call_args_list],
                             [(size,seed,split) for size in ('4B','9B') for seed in pipe.SEEDS
                              for split in pipe.SPLITS])

    def test_frozen_training_label_axis(self):
        from v2_r2_calibrate import training_gold
        from v2_r2_collect import FROZEN, read
        items = read(FROZEN/'train.json')
        gold = training_gold(items)
        self.assertEqual(len(gold),2247)
        self.assertTrue(all(gold[it['id']] in range(len(it['options'])) for it in items))
