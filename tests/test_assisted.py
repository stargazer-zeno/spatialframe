import copy,json,tempfile,unittest
from pathlib import Path
from mirrorframe.assisted import PROTOCOL,FIELDS,validate_review,export_reviewed_pairs,read_blind
from mirrorframe.assisted_ui import build_ui
from mirrorframe.io import write_jsonl,read_jsonl

class AssistedTests(unittest.TestCase):
    def sample(self):
        return dict(sample_id='s',image='i.png',question='Which hand?',image_width=100,image_height=100,
            protocol=PROTOCOL,packet_id='v1',machine={'origin':'model'},status='pending',evidence_verified=False,
            target_box=[70,10,90,30],owner_box=[10,0,95,100],keypoints={'left_shoulder':[60,40],'right_shoulder':[40,40]},
            identity='left',answerable=True,visibility='visible',target_description='raised hand',owner_description='person',
            difficulty_tags=[],notes='',pair_questions={'body':'Which hand?','screen':'Where relative to shoulders?'},pair_verified=True)
    def reviewed(self,r):
        r=copy.deepcopy(r);r['status']='human_reviewed';r['human_review']={'reviewer_id':'test_human','reviewed_at':'2026-10-03T00:00:00Z','confirmed_fields':{k:copy.deepcopy(r.get(k)) for k in FIELDS}};return r
    def test_no_machine_auto_approval(self):
        r=self.sample();self.assertIn('not human reviewed',validate_review(r,r));self.assertEqual(validate_review(self.reviewed(r),r),[])
    def test_change_invalidates_and_provenance_protected(self):
        base=self.sample();r=self.reviewed(base);r['identity']='right';self.assertIn('record edited after confirmation',validate_review(r,base))
        r=self.reviewed(base);r['machine']['origin']='human';self.assertIn('changed protected field: machine',validate_review(r,base))
    def test_pose_matching_and_low_confidence(self):
        from scripts.annotation.build_packet import match_pose
        pred={'boxes':[[10,0,95,100]],'keypoints':[[[50,50] for _ in range(17)]],'scores':[[.9 for _ in range(17)]]}
        pred['scores'][0][5]=.1
        kp,index,error=match_pose([10,0,95,100],pred,100,100)
        self.assertEqual(index,0);self.assertIsNone(error);self.assertIsNone(kp['left_shoulder']);self.assertEqual(kp['right_shoulder'],[50,50])
        pred['boxes'].append([11,0,95,100])
        self.assertIsNone(match_pose([10,0,95,100],pred,100,100)[1])

    def test_gold_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p';write_jsonl(p,[{'sample_id':'x','answer':'A'}]);self.assertRaises(ValueError,read_blind,p)
    def test_pair_export_gates(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);base=self.sample();write_jsonl(p/'base',[base]);write_jsonl(p/'sel',[dict(sample_id='s',image='i.png',part='human_upper_limb',source_group='g',pilot_split='train')])
            cases=[('pending',base,0),('reviewed',self.reviewed(base),1),('missing',self.reviewed({**base,'keypoints':{}}),0),('boundary',self.reviewed({**base,'target_box':[40,10,60,30]}),0),('no_pair',self.reviewed({**base,'pair_verified':False}),0)]
            for name,row,n in cases:
                write_jsonl(p/'sub',[row]);r=export_reviewed_pairs(p/'base',p/'sub',p/'sel',p/name);self.assertEqual(r['pairs'],n)
            records=read_jsonl(p/'reviewed');self.assertFalse(records[0]['evidence_verified']);self.assertNotIn('reviewer_ids',records[0])
    def test_invalid_points(self):
        b=self.sample();r=self.reviewed({**b,'keypoints':{'left_shoulder':[float('nan'),10]}});self.assertTrue(validate_review(r,b))
    def test_duplicate_submission_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r=self.sample();write_jsonl(p/'base',[r]);write_jsonl(p/'sub',[r,r]);write_jsonl(p/'sel',[])
            self.assertRaises(ValueError,export_reviewed_pairs,p/'base',p/'sub',p/'sel',p/'out')
if __name__=='__main__':unittest.main()
