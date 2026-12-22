"""Test single-run S3f attribution. Use unittest discovery with src:scripts.

Verify the original demo's last input against the fixed SymPL prompt, then
exercise unmapped colors, coverage shifts and flip semantics on small cases.
"""
from hashlib import sha256
import json
from pathlib import Path
import unittest

from PIL import Image,ImageDraw

from v4_s3f_compare import (check_names,difference,final_color,pair_summary,
                             times,summary)


def canvas():
    im=Image.new('RGB',(512,512),'black')
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,255,511),fill='yellow')
    draw.ellipse((91,91,109,109),fill='red')
    return im


class Readout(unittest.TestCase):
    def test_model_words_and_ambiguity(self):
        expected={('left_right',False):'p'}
        for word,label in [('yellow','match'),('Black!','mismatch'),('yellow or black','multiple_colors'),
                           ('red','unparsed')]:
            trace=dict(category='left_right',calls=[dict(answer=word,prompt_sha256='p')])
            self.assertEqual(final_color(trace,canvas(),expected),label)
            self.assertEqual(final_color(trace,canvas(),{}),'other_prompt')
            self.assertEqual(final_color(trace,None,expected),'no_final_input')

    def test_demo(self):
        report=Path('reports/v4_s3b_runtime')
        row=json.loads((report/'demo.json').read_bytes())['trace']
        last=row['calls'][-1]
        with Image.open(report/'layout.png') as im:
            self.assertEqual(sha256(im.tobytes()).hexdigest(),last['images'][0]['rgb'])
            key=('left_right',False)
            self.assertEqual(final_color(row,im,{key:last['prompt_sha256']}),'match')

    def test_names_ignore_article_order_only(self):
        question='Which object is the red car facing towards, the bus or the bike?'
        row=dict(category='facing',viewer='the red car',names=['the bike','bus','red car'])
        self.assertTrue(all(check_names(row,question).values()))
        self.assertFalse(check_names(dict(row,viewer='bus'),question)['viewer'])
        self.assertFalse(check_names(dict(row,names=['car','bike','bus']),question)['names'])


class Attribution(unittest.TestCase):
    def setUp(self):
        self.ids=list('abcdef')
        self.gold=dict(zip(self.ids,[1,0,1,1,1,0]))
        self.index={i:dict(group=j//2) for j,i in enumerate(self.ids)}
        self.rows={i:dict(sympl=a,pixel=b) for i,a,b in zip(self.ids,
                   [1,0,0,0,-1,1],[1,-1,1,0,1,1],strict=True)}

    def test_coverage(self):
        row=difference(self.ids,self.index,self.rows,self.gold,'sympl','pixel')
        self.assertEqual(row['common'],4)
        self.assertEqual(row['events']['added_correct'],1)
        self.assertEqual(row['events']['lost_correct'],1)
        self.assertEqual(row['delta']['wins'],1)
        self.assertEqual(row['delta']['losses'],2)
        self.assertEqual(row['common_delta']['losses'],1)

    def test_pair_match_is_not_correctness(self):
        pairs=[('a','b'),('c','d'),('e','f')]
        row=pair_summary(self.ids,pairs,self.index,self.rows,self.gold,['sympl','pixel'])
        self.assertEqual(row['all']['scores']['sympl']['both'],1)
        self.assertEqual(row['change']['scores']['sympl']['available'],1)
        self.assertEqual(row['preserve']['scores']['sympl']['follows_change'],1)
        self.assertEqual(row['preserve']['scores']['sympl']['both'],0)
        with self.assertRaises(ValueError):
            pair_summary(self.ids,pairs+pairs,self.index,self.rows,self.gold,['sympl','pixel'])

    def test_costs_cover_failures(self):
        rows={i:dict(seconds=2.,calls=[dict(seconds=1.)]) for i in self.ids}
        details={i:dict(status='answered',category=True,viewer=True,names=True,
                        color='match' if j else 'no_final_input') for j,i in enumerate(self.ids)}
        r=summary(self.ids,self.index,rows,details,self.rows,self.gold,[],['sympl','pixel'])
        self.assertEqual(r['pipeline_seconds']['total'],12.)
        self.assertEqual(r['last_canvas_call_seconds']['n'],5)
        self.assertEqual(r['scores']['sympl']['available'],5)
        self.assertEqual(r['scores']['pixel']['correct'],3)
        with self.assertRaises(ValueError):
            times([1,float('nan')])


class HssdSensitivity(unittest.TestCase):
    def test_displayed_choice_must_agree_and_be_terminal(self):
        from v4_s3f_hssd import displayed
        labels = ['in front of', 'behind']
        for x in ('A','in front of'):
            self.assertEqual(displayed(f'<answer>{x}</answer>',labels),(0,'strict'))
        self.assertEqual(displayed('<answer>B. behind</answer>',labels),(1,'displayed'))
        for x in ('B. in front of','C. behind','behind or in front of','B.'):
            self.assertEqual(displayed(f'<answer>{x}</answer>',labels)[0],-1)
        tag='<answer>A. in front of</answer>'
        for x in (tag+tag,tag+' more',tag[:-1]):
            self.assertEqual(displayed(x,labels)[0],-1)

    def test_displayed_choice_rotation_preserves_original_scores(self):
        from v4_s3f_hssd import sensitivity
        strict={'i':[1,-1]}
        q={'i':{'options':['left','right']}}
        rows=[dict(job=dict(uid='i',turn=t,perm=p),reply=f'<answer>{a}</answer>')
              for t,p,a in [(0,[0,1],'B'),(1,[1,0],'A. right')]]
        extended, counts=sensitivity(rows,q,strict)
        self.assertEqual(extended,{'i':[1,1]})
        self.assertEqual(counts['all']['displayed'],1)
        self.assertEqual(counts['native']['displayed'],0)
        self.assertEqual(strict,{'i':[1,-1]})
        with self.assertRaises(ValueError):
            sensitivity(rows,q,{'i':[0,-1]})
