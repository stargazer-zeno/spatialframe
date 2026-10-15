"""Check trajectory preparation split isolation before expensive tool calls.

Run with unittest; synthetic rows exercise exclusion and contamination rejection.
"""
import unittest
from mirrorframe.trajectory_tools import train_rows


class TrajectoryPreparationTests(unittest.TestCase):
    def row(self, sid, source, split):
        return dict(sample_id=sid,source_group=source,split=split)

    def test_only_main_train(self):
        main=[self.row('a','a','train'),self.row('b','b','dev')]
        reserve=[self.row('c','c','train'),self.row('d','d','dev')]
        self.assertEqual([r['sample_id'] for r in train_rows(main,reserve)],['a'])

    def test_reject_source_leakage(self):
        with self.assertRaisesRegex(ValueError,'cross-split'):
            train_rows([self.row('a','x','train'),self.row('b','x','dev')],[])
        with self.assertRaisesRegex(ValueError,'main/reserve'):
            train_rows([self.row('a','x','train')],[self.row('b','x','train')])

    def test_reject_duplicate_id(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):
            train_rows([self.row('a','x','train'),self.row('a','y','train')],[])
