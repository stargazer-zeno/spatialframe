"""Exercise the blinded pose schema, full-source sampling and immutable match rules.

Run with unittest discovery. Uses synthetic public inputs and temporary paths only.
"""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import animal_blind_pose as pilot


class BlindedPawTest(unittest.TestCase):
    def test_unknown_and_invalid_landmarks(self):
        values=dict.fromkeys(pilot.PAWS)
        self.assertEqual(pilot.pose_points(dict(values,subject_status='ambiguous')),{})
        value=dict(values,left_front=[30,455],subject_status='single')
        self.assertEqual(pilot.pose_points(value),{'left_front':[30,455]})
        for change in ({'subject_status':'ambiguous'}, {'answer':'A'}, {'left_hind':[False,7]},
                       {'right_front':[1001,4]}, {'left_front':[1,float('nan')]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pilot.pose_points(dict(value,**change))

    def test_matching_is_unique_and_semantic(self):
        options=['D. Right posterior','C. Left hind leg','B. Right front','A. Left front']
        box=[10,20,30,40]
        self.assertEqual(pilot.match({'left_hind':[10,40]},box,options),(1,'unique_match'))
        self.assertEqual(pilot.match({'left_hind':[30,41]},box,options),(None,'no_named_foot_in_box'))
        self.assertEqual(pilot.match({'left_hind':[10,40],'right_front':[11,30]},box,options),(None,'multiple_feet_in_box'))
        self.assertEqual(pilot.match({'left_hind':[10,40]},None,options),(None,'target_unavailable'))
        self.assertEqual(pilot.match({'left_hind':[10,40]},box,options[:3]+options[:1]),(None,'ambiguous_option_mapping'))

    def test_panel_deduplicates_before_cut(self):
        rows=[];meta={}
        for i in range(90):
            row=dict(id=str(i),image=str(i),question='q',options=list('abcd'))
            rows.append(row)
            meta[str(i)]=dict(row,source_group=str(i//2 if i<10 else i),image_sha256=str(i-1 if i==12 else i),category='animal')
        selected,_,pool=pilot.select_public(rows,meta)
        self.assertEqual(pool,90)
        self.assertEqual(len(set(meta[k]['image_sha256'] for k in selected)),64)
        self.assertEqual(len(set(meta[k]['source_group'] for k in selected)),64)
        self.assertEqual(pilot.select_public(rows[::-1],meta)[0],selected)

    def test_scoring_requires_blind_freeze(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError) as failure:
            pilot.score(Path(d))
        self.assertIn('predictions_freeze',str(failure.exception))
