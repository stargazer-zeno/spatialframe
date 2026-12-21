"""Check S1 leakage, contrasts, audit, and review logic with synthetic fixtures.

Run unittest discovery with PYTHONPATH=src:scripts. No review files are produced.
"""
import random
import unittest

import numpy as np

from mirrorframe.spatial_input_v4 import predict, parse_limb
from v4_s1_dev import paired_power, measure
from v4_s1_packet import make_group, screen, sentence
from v4_s1_review import pending, merge_responses
from v4_s1_verify import review_check, contrast_stats


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.photo=np.zeros((100,100,3),dtype=np.uint8)
        self.points=np.zeros((17,2))
        self.points[9:11]=[(90,10),(20,80)]
        self.q=sentence('wrist',True,True,'base')

    def answer(self,text,options=('left','right'),**extra):
        return predict(pixels=self.photo,question=text,options=options,
                       observe=lambda p:self.points,**extra)

    def test_options_and_metadata(self):
        self.assertEqual(self.answer(self.q),dict(aware=0,screen_only=1,body_only=0))
        self.assertEqual(self.answer(self.q,['right','left'])['aware'],1)
        for key in ['benchmark','subset','id','filename','answer','pair']:
            with self.assertRaises(TypeError):
                self.answer(self.q,**{key:'unused'})
        with self.assertRaises(ValueError):
            self.answer(self.q,['left','left'])

    def test_unresolved(self):
        for bad in ('Which wrist is higher?',self.q+' lower', self.q+' vertical centerline'):
            self.assertIsNone(parse_limb(bad))
        self.points[9,0]=50
        self.assertIsNone(self.answer(self.q)['screen_only'])
        self.points[9,1]=80
        self.assertIsNone(self.answer(self.q))
        self.points[9,1]=np.nan
        self.assertIsNone(self.answer(self.q))

    def test_frame_and_entity_interventions(self):
        pairs=[]
        for slot in range(10):
            r=dict(sha=str(slot),parts={'wrist':self.points[9:11].tolist()},size=[100,100])
            pairs.extend(make_group(r,slot,random.Random(slot)))
        public,truth=map(list,zip(*pairs))
        pred={r['id']:self.answer(r['question']) for r in public}
        result=measure(truth,pred)
        self.assertEqual(result['aware']['both'],10)
        self.assertEqual(result['body_only']['both'],0)
        self.assertEqual(result['screen_only']['both'],0)
        controls=contrast_stats(public,truth,pred)['pairs']
        for kind,flips in [('frame',10),('entity',10),('irrelevant',0),('paraphrase',0)]:
            self.assertEqual(controls[kind]['label_change'],flips)
        pred[truth[0]['id']]=None
        self.assertEqual(measure(truth,pred)['aware']['both'],9)

    def test_screen_same_side(self):
        self.points[10,0]=60
        a=self.answer(sentence('wrist',True,False,'base'))
        b=self.answer(sentence('wrist',False,False,'base'))
        self.assertEqual(a['aware'],b['aware'])
        self.assertNotEqual(a['body_only'],b['body_only'])

    def test_screen_near_and_exact(self):
        history=dict(hashes={'abc':[0,2**64-1]},legacy_sha=['def'],coco_ids=[4])
        hashes=[255,2**32-1,2**32-2,65535,65535,65535,65535,2**64-256]
        rows=[dict(dh=[h,h],sha=str(i),coco=i,flickr=i*100000) for i,h in enumerate(hashes)]
        rows[3]['flickr']=100010
        rows[5]['sha']='abc'
        rows[6]['sha']='def'
        good,why=screen(history,rows)
        self.assertEqual(good,[rows[1]])
        self.assertEqual(why,{0:'history_near',2:'cohort_near',3:'flickr_block',
                              4:'id_or_sha',5:'id_or_sha',6:'id_or_sha',7:'history_near'})

    def test_power_uses_independent_groups(self):
        self.assertEqual(paired_power(43/60),2248)
        self.assertLess(paired_power(.1),paired_power(.3))
        with self.assertRaises(ValueError):
            paired_power(.01)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.groups=[dict(group=list(range(20)),sample=3),dict(group=[20,21],sample=21)]
        self.labels={i:'left' for i in range(22)}

    def packet(self,answers):
        return dict(seal='a',split='dev',answers={i:dict(choice=c) for i,c in answers.items()})

    def run_import(self,*packets):
        return merge_responses(self.groups,self.labels,'a','dev',packets)

    def test_tail_and_order(self):
        rows=[dict(id=i) for i in range(22)]
        review_check(rows,self.groups)
        self.assertEqual(pending(self.groups,{},self.labels)['pending'],[3,21])
        with self.assertRaises(ValueError):
            review_check(rows,self.groups[:1])
        with self.assertRaises(ValueError):
            review_check(rows[::-1],self.groups)

    def test_expansion_is_not_approval(self):
        for issue in ['invalid','uncertain','right']:
            first=self.packet({3:issue,21:'left'})
            status=self.run_import(first)
            self.assertEqual(len(status['pending']),19)
            self.assertEqual(status['checked_ids'],[3,21])
            self.assertEqual(status['sample_passed_groups'],[1])
            last=self.run_import(first,self.packet({i:'left' for i in status['pending']}))
            self.assertEqual(last['pending'],[])
            self.assertEqual(last['unresolved'],[3])
            self.assertFalse(last['evidence_verified'])
            self.assertEqual(last['reviewed'],21)

    def test_reject_unissued_wrong_split_and_conflicts(self):
        with self.assertRaises(ValueError):
            self.run_import(self.packet({3:'right',4:'left'}))
        with self.assertRaises(ValueError):
            self.run_import(dict(self.packet({3:'right'}),split='reserved'))
        with self.assertRaises(ValueError):
            self.run_import(self.packet({3:'right'}),self.packet({3:'left'}))


class SupplementTests(unittest.TestCase):
    def test_held_out_membership_and_tail(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from v4_s1_packet import read, save, dumps
        from v4_s1_supplement import filehash, supplement
        with TemporaryDirectory() as tmp:
            run=Path(tmp)
            folder=run/'cohort'
            folder.mkdir()
            sha=[str(i) for i in range(309)]
            rows=[dict(sha=k,parts={'knee':[[10,20],[80,70]]},size=[100,100],split='synthetic')
                  for k in sha]
            inventory=run/'inventory.jsonl'
            inventory.write_text('\n'.join(map(dumps,rows)))
            save(folder/'sources.json',{k:{} for k in sha[:300]})
            save(folder/'reserved.public.json',[dict(image_sha256=k,id=k+'_'+str(j))
                                                for k in sha[:300] for j in range(4)])
            save(folder/'manifest.json',dict(inputs={inventory.name:filehash(inventory)},
                                              files={p.name:filehash(p) for p in folder.iterdir()}))
            save(run/'quarantine.json',dict(suspect=dict(dev=[],reserved=sha[:9]),unused_order=sha[300:]))
            save(run/'audit.json',dict(manifest_sha256=filehash(folder/'manifest.json'),
                                       quarantine_sha256=filehash(run/'quarantine.json')))
            supplement(run,run,run/'new')
            new=run/'new/cohort'
            self.assertEqual([len(g['group']) for g in read(new/'reserved.review.json')],[20,16])
            self.assertEqual(set(read(new/'sources.json')),set(sha[300:]))
            strict=read(new/'strict_ids.json')
            self.assertEqual(len(strict),1200)
            self.assertNotIn('8_3',strict)
            self.assertIn('9_0',strict)


class RedrawTests(unittest.TestCase):
    def test_review_only_surviving_members(self):
        from v4_s1_redraw import redraw
        groups=[dict(group=[0,1,2],sample=0),dict(group=[3,4],sample=3),dict(group=[5],sample=5)]
        self.assertEqual(redraw(groups,{0,1,4,5},11),[dict(parent_batch=1,group=[2],sample=2)])
        self.assertEqual(redraw(groups,{1},11),[])
