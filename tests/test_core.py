import tempfile
import unittest
from pathlib import Path

from PIL import Image

from mirrorframe.agent import run_agent
from mirrorframe.annotations import validate_annotation
from mirrorframe.evaluate import evaluate, compare
from mirrorframe.geometry import box_valid, point_to_original
from mirrorframe.io import safe_image
from mirrorframe.semantics import canonical, option_map, project_option
from mirrorframe.tools import VisualTools
from mirrorframe.train import make_example


class CoreTests(unittest.TestCase):
    def test_semantic_options(self):
        self.assertEqual(canonical("C. Left posterior"), "left_hind")
        self.assertEqual(canonical("right hind leg"), "right_hind")
        self.assertEqual(project_option("left", ["A.Right", "B. Left"]), "B")
        self.assertIsNone(project_option("unknown", ["A.Left", "B.Right"]))
        for options in (["A. Left", "B. Left"], ["A. Left", "A. Right"], ["A. Left", "B. nonsense"]):
            with self.assertRaises(ValueError): option_map(options)
        with self.assertRaises(ValueError): project_option("left_front", ["A.Left", "B.Right"])

    def test_geometry(self):
        self.assertTrue(box_valid([0,0,100,100],100,100))
        self.assertFalse(box_valid([0,0,float('nan'),10],100,100))
        self.assertFalse(box_valid([-1,0,10,10],100,100))
        self.assertEqual(point_to_original([5,7],[20,30,60,80]),[25,37])

    def test_real_tools_and_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); image = root/'image.png'
            Image.new('RGB',(100,80),'red').save(image)
            tools = VisualTools(image, root/'views')
            obs = tools.execute('crop_view',{'box':[20,10,60,50], 'context':0})
            with Image.open(obs['view_path']) as crop: self.assertEqual(crop.size,(40,40))
            self.assertEqual(obs['local_to_original'][0][2],20)
            self.assertEqual(tools.execute('locate_parts',{})['status'],'error')
            with self.assertRaises(ValueError): tools.execute('crop_view',{'box':[0,0,10,10]})
            self.assertEqual(tools.execute('render_frame',{'observation_ids':['imagined']})['status'],'error')
            with self.assertRaises(ValueError): safe_image(root,'../../missing.png')

    def test_missing_predictions_count_as_errors(self):
        gold=[{'sample_id':'a','semantic_answer':'left','source_group':'g','pair_id':'p','frame':'body'},
              {'sample_id':'b','semantic_answer':'right','source_group':'g','pair_id':'p','frame':'screen'}]
        report=evaluate(gold,[{'sample_id':'a','semantic_answer':'left'}])
        self.assertEqual(report['accuracy'],.5)
        self.assertEqual(report['pair_accuracy'],0)
        self.assertEqual(report['missing'],1)
        with self.assertRaises(ValueError): evaluate(gold,[{'sample_id':'x','semantic_answer':'left'}])
        with self.assertRaises(ValueError): evaluate(gold,[{'sample_id':'a'},{'sample_id':'a'}])

    def test_pair_validation(self):
        with self.assertRaises(ValueError):
            evaluate([{'sample_id':'a','semantic_answer':'left','pair_id':'p','frame':'body'}],[])

    def test_tool_effects(self):
        gold=[{'sample_id':'a','semantic_answer':'left'},{'sample_id':'b','semantic_answer':'right'}]
        before=[{'sample_id':'a','semantic_answer':'right'},{'sample_id':'b','semantic_answer':'right'}]
        after=[{'sample_id':'a','semantic_answer':'left'},{'sample_id':'b','semantic_answer':'left'}]
        self.assertEqual(compare(gold,before,after)['wrong_to_right'],1)
        self.assertEqual(compare(gold,before,after)['right_to_wrong'],1)

    def test_training_and_annotation_gates(self):
        self.assertTrue(validate_annotation({'status':'pending'}))
        row={'split':'dev','semantic_answer':'left','question':'Which hand?'}
        with self.assertRaises(ValueError): make_example(row,'semantic')
        row['split']='train'
        with self.assertRaises(ValueError): make_example(row,'state')
        prompt,target=make_example(row,'semantic')
        self.assertNotIn('semantic_answer',row['question'])
        self.assertEqual(target,{'semantic_answer':'left'})

    def test_agent_uses_actual_observations_and_no_gold(self):
        class Policy:
            def __init__(self): self.calls=0; self.prompts=[]
            def generate(self, images, prompt):
                self.prompts.append(prompt); self.calls+=1
                if self.calls==1: text='{"state":{"evidence_refs":["original"]},"action":"crop_view","arguments":{"box":[10,10,60,60],"context":0}}'
                else: text='{"state":{"frame":"body","body_identity":"left","target_box":[10,10,60,60],"owner_box":[0,0,100,100],"evidence_refs":["obs_1"]},"action":"answer","semantic_answer":"left"}'
                return {'text':text,'generated_tokens':20,'elapsed_seconds':0}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); Image.new('RGB',(100,100)).save(root/'im.png')
            policy=Policy(); result=run_agent(policy,root/'im.png','Which hand?',['A.Right','B.Left'],root/'views')
            self.assertEqual(result['option'],'B')
            self.assertEqual(result['tool_calls'],1)
            self.assertNotIn('A.Right',policy.prompts[0])
            self.assertIn('crop_box_original',policy.prompts[1])
            self.assertNotIn('view_path',policy.prompts[1])


if __name__=='__main__': unittest.main()
