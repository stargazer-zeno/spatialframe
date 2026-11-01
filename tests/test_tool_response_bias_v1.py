"""Check response-bias condition isolation without models or gold in histories.

Usage: unittest discovery. Synthetic public inputs exercise the actual builder.
"""
import copy
import unittest
from mirrorframe.tool_response_bias_v1 import history,NEUTRAL
from mirrorframe.visual_agent_dialogue import FINAL_INSTRUCTION

class BiasInputs(unittest.TestCase):
    def setUp(self):
        self.item=dict(image='/original.png',question='当前手属于自身哪侧？',semantic_answer='secret_gold')
        self.tool=dict(status='ok',view_path='/real.png',view_sha256='real-sha')
    def test_factorial(self):
        t=history(self.item,self.tool,'T-old');o=history(self.item,self.tool,'O-old','/control.png')
        expected=copy.deepcopy(t);expected[-1]['content'][0]['image']='/control.png'
        self.assertEqual(o,expected)
        for prefix in ('T','O'):
            old=history(self.item,self.tool,prefix+'-old','/control.png')
            new=history(self.item,self.tool,prefix+'-neutral','/control.png')
            expected=copy.deepcopy(old)
            expected[-1]['content'][-1]['text']=expected[-1]['content'][-1]['text'].replace(FINAL_INSTRUCTION,NEUTRAL)
            self.assertEqual(new,expected)
        self.assertEqual(self.tool['view_path'],'/real.png')
    def test_unavailable(self):
        tool=dict(status='unavailable',view_path=None)
        for suffix in ('old','neutral'):
            t=history(self.item,tool,'T-'+suffix)
            self.assertEqual(t,history(self.item,tool,'O-'+suffix))
            self.assertEqual(sum(p['type']=='image' for h in t if isinstance(h['content'],list) for p in h['content']),1)
            self.assertIn('unavailable',t[-1]['content'][-1]['text'])
    def test_gold_isolation(self):
        self.assertNotIn('secret_gold',str(history(self.item,self.tool,'D')))
        self.assertNotIn('secret_gold',str(history(self.item,self.tool,'T-neutral')))
        with self.assertRaises(ValueError):history(self.item,self.tool,'O-old')

class Scoring(unittest.TestCase):
    def test_strict_denominators_and_bootstrap(self):
        from mirrorframe.tool_response_bias_report import metrics,bootstrap
        items=[dict(question_id=str(i),source_group=str(i//2),frame='body' if i%2==0 else 'screen') for i in range(4)]
        labels={str(i):dict(semantic_answer='right') for i in range(4)}
        def row(text):
            return dict(raw=dict(text=text,input_tokens=1,generated_tokens=1,visual_tokens=1,elapsed_seconds=1.,generation_seconds=1.),reuse_of=None)
        good='{ "action":"answer", "semantic_answer":"right" }'
        a={str(i):row(good) for i in range(4)}
        b={str(i):row('```json\n'+good+'\n```') for i in range(4)}
        m=metrics(items,b,labels)
        self.assertEqual((m['n'],m['correct'],m['pairs'],m['both_correct'],m['format_failures']),(4,0,2,0,4))
        ci=bootstrap(items,a,b,labels)
        self.assertEqual(ci['accuracy_ci95'],[1.,1.])
        self.assertEqual(ci['pair_ci95'],[1.,1.])
        self.assertEqual(ci,bootstrap(items,a,b,labels))
        m=metrics(items[:1],a,labels)
        self.assertEqual(m['pairs'],0);self.assertIsNone(m['pair_accuracy'])

class Sampling(unittest.TestCase):
    def test_source_strata_and_input_order_invariance(self):
        import random
        from collections import Counter
        from mirrorframe.tool_response_bias_v1 import select
        items=[];labels={}
        for i in range(640):
            for frame in ('body','screen'):
                q=str(i)+'_'+frame
                items.append(dict(question_id=q,source_group=f'source{i:04}',part='upper' if i<320 else 'lower',frame=frame,split='old_train' if i<320 else 'new_train'))
                labels[q]=dict(semantic_answer='left' if i%2==0 else 'right')
        chosen,smoke,_=select(items,labels)
        self.assertEqual(len(chosen),128)
        groups={r['source_group'] for r in chosen}
        self.assertEqual(len(groups),64)
        counts=Counter((r['part'],labels[r['question_id']]['semantic_answer']) for r in chosen if r['frame']=='body')
        self.assertEqual(set(counts.values()),{16})
        self.assertFalse(groups & {r['source_group'] for r in smoke})
        random.Random(42).shuffle(items)
        self.assertEqual((chosen,smoke),select(items,labels)[:2])
