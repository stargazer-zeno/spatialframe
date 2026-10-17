"""Check truthful pair tasks, balanced exposure and single-question isolation.

Run with unittest discovery; reads accepted train annotations and exercises the
new pair builder without loading weights or generating new labels.
"""
from collections import Counter
import unittest
from mirrorframe.frame_pair import pairs, partition, supervision, smoke_rows


class FramePairTests(unittest.TestCase):
    def test_truth_and_exposure(self):
        grouped=pairs(partition()['train']);self.assertEqual(len(grouped),320)
        exposures={};positions={}
        for group in ('PAIR','REPEAT'):
            exposure=Counter();position=Counter()
            for pair in grouped.values():
                gold={r['sample_id']:r for r in pair.values()}
                for slot in range(4):
                    prompt,target,task,ids=supervision(pair,group,slot)
                    self.assertEqual(list(target.values()),[gold[q]['semantic_answer'] for q in ids])
                    for i,q in enumerate(ids):
                        exposure[q]+=1;position[q,'single' if slot<2 else i]+=1
                        self.assertNotIn(q,prompt)
                    if slot<2:self.assertEqual(supervision(pair,'PAIR',slot),supervision(pair,'REPEAT',slot))
                    else:
                        self.assertEqual(list(target),['answer_1','answer_2'])
                        self.assertEqual(ids[0]==ids[1],group=='REPEAT')
            exposures[group]=exposure;positions[group]=position
        self.assertEqual(exposures['PAIR'],exposures['REPEAT']);self.assertEqual(set(exposures['PAIR'].values()),{3})
        self.assertEqual(positions['PAIR'],positions['REPEAT']);self.assertEqual(set(positions['PAIR'].values()),{1})

    def test_pair_integrity_rejects_wrong_target(self):
        rows=partition()['train'][:2]
        pair=next(iter(pairs(partition()['train']).values()))
        a,b=dict(pair['body']),dict(pair['screen']);b['target_box']=[0,0,1,1]
        with self.assertRaises(ValueError):pairs([a,b])
        with self.assertRaises(ValueError):pairs([a])
        with self.assertRaises(ValueError):supervision(pair,'UNKNOWN',0)

    def test_smoke_has_both_relations_all_slots(self):
        rows=[]
        for pid,pair in pairs(partition()['train']).items():
            for slot in range(4):
                rows.append(dict(pair_id=pid,slot=slot,relation='same' if pair['body']['semantic_answer']==pair['screen']['semantic_answer'] else 'opposite'))
        selected=smoke_rows(rows)
        self.assertEqual(len(selected),8)
        self.assertEqual({(r['relation'],r['slot']) for r in selected},{(r,s) for r in ('same','opposite') for s in range(4)})

    def test_strict_raw_scoring(self):
        from mirrorframe.frame_pair_report import strict_answer
        self.assertEqual(strict_answer('{"semantic_answer":"left"}'),'left')
        for raw in ('[["semantic_answer","left"]]', '{"semantic_answer":"left","semantic_answer":"left"}', '{"semantic_answer":"left","extra":0}', '```json\n{"semantic_answer":"left"}\n```'):
            self.assertIsNone(strict_answer(raw))
