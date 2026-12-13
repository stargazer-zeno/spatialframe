"""Exercise R0 partitioning and receipt eligibility on CPU-only synthetic inputs.

Run with unittest discovery. Tests check repeatable grouped assignments, semantic
four-way choices, abstentions and receipt integrity without opening NAS labels.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from v2_r0_setup import partition, strict_answer


class R0Tests(unittest.TestCase):
    def test_grouped_stratification(self):
        rows = [dict(id=f'{f}{i}', family=f, source_group=f'{f}{max(1,i)}')
                for f in ('human2', 'animal4') for i in range(12)]
        result = partition(rows)
        self.assertEqual(result, partition(rows))
        for family in ('human2', 'animal4'):
            counts = [sum(r['family'] == family and r['fold'] == i for r in result) for i in range(5)]
            self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertEqual(len({(r['source_group'], r['fold']) for r in result}), 22)

    def test_four_way_requires_exact_semantics(self):
        kimi = dict(choice='D', attempts=[dict(model='kimi-k2.5', status=200, text='D. Right hind')])
        gpt = dict(status='ok', model_output=dict(choice='Right front'))
        options = ['Left front', 'Right front', 'Left hind', 'Right hind']
        self.assertIsNone(strict_answer(gpt, kimi, options))
        gpt['model_output']['choice'] = 'RIGHT HIND'
        self.assertEqual(strict_answer(gpt, kimi, options), 'right hind')

    def test_abstain_and_conflicting_receipt(self):
        kimi = dict(choice='?', attempts=[dict(model='kimi-k2.5', status=200, text='?')])
        gpt = dict(status='ok', model_output=dict(choice='left'))
        self.assertIsNone(strict_answer(gpt, kimi, ['Left', 'Right']))
        kimi['choice'] = 'A'
        with self.assertRaises(ValueError):
            strict_answer(gpt, kimi, ['Left', 'Right'])
