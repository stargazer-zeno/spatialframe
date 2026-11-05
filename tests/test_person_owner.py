"""Test person-type filtering and scoped integration without model inference.

Usage: unittest discovery. Synthetic detection/pose fixtures verify unchanged
ranking, target proposals, capture/restoration and honest unavailable results.
"""
import unittest
import numpy as np
from PIL import Image
from mirrorframe.person_owner import person_candidate,PersonOwnerLocator


class PersonOwnerTests(unittest.TestCase):
    def test_whole_words(self):
        for label in ('person','man shirtless','woman wearing shirt','speed skater','lacrosse player'):
            self.assertTrue(person_candidate(dict(label=label)))
        for label in ('shirt','pants','humanlike','womanhood','hand',''):
            self.assertFalse(person_candidate(dict(label=label)))

    def locator(self,owners):
        obj=PersonOwnerLocator.__new__(PersonOwnerLocator);calls=[]
        def detect(image,text):
            calls.append(text)
            return owners if len(calls)==1 else [dict(box=[10.,10.,20.,20.],score=.9,label='hand')]
        def pose(*args,**kwargs):
            return np.full((1,17,2),40.),np.ones((1,17))
        obj.detect=detect;obj.pose=pose
        return obj,calls,detect,pose

    def test_clothing_removed_before_direction_and_target_retained(self):
        shirt=dict(box=[0.,0.,20.,20.],score=.95,label='shirt');person=dict(box=[20.,10.,90.,95.],score=.8,label='person')
        obj,calls,detector,pose=self.locator([shirt,person]);r=obj(Image.new('RGB',(100,100)),'左侧人物的举起的手属于其自身的左侧还是右侧？')
        self.assertEqual(r['status'],'ok');self.assertEqual(r['selected_owner'],person);self.assertEqual(r['selected_target']['label'],'hand')
        self.assertEqual(r['owner_filter']['trace'][0]['all_candidates'],[shirt,person]);self.assertIs(obj.detect,detector);self.assertIs(obj.pose,pose)
        self.assertEqual(len(calls),2)

    def test_no_person_never_falls_back_to_clothing(self):
        obj,calls,detector,_=self.locator([dict(box=[0.,0.,20.,20.],score=.9,label='shirt')]);r=obj(Image.new('RGB',(100,100)),'人物的举起的手属于其自身的左侧还是右侧？')
        self.assertEqual(r['status'],'unavailable');self.assertNotIn('selected_owner',r);self.assertEqual(len(calls),1);self.assertIs(obj.detect,detector)
