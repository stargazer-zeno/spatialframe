"""Check strict versus sensitivity scoring and separate identity ranking.

Usage: unittest discovery; synthetic outputs against accepted dev rows produce
assertions only. No real inference, frozen artifact writes or gold repair.
"""
import json
import unittest
from mirrorframe.io import read_jsonl
from mirrorframe.paired_diagnostic import DATA,select
from mirrorframe.pose_report import calculate,GROUPS

class PoseReportTests(unittest.TestCase):
    def test_format_failure_kept_and_oracle_ranked_separately(self):
        gold=select(read_jsonl(DATA),'dev')[:2]
        # Select a full pair, independently of sample sort adjacency.
        all_rows=select(read_jsonl(DATA),'dev')
        gold=[r for r in all_rows if r['pair_id']==gold[0]['pair_id']]
        records={g:[dict(sample_id=r['sample_id'],raw=dict(text=json.dumps({'semantic_answer':r['semantic_answer']}))) for r in gold] for g in GROUPS}
        original=records['G'][0]['raw']['text']
        records['G'][0]['raw']['text']='```json\n'+original+'\n```'
        metrics,details=calculate(gold,records)
        self.assertEqual(metrics['groups']['G']['accuracy'],.5)
        self.assertEqual(metrics['groups']['G']['pair_accuracy'],0)
        self.assertEqual(metrics['groups']['G']['status_counts']['format_failure'],1)
        self.assertEqual(metrics['format_sensitivity']['G']['correct'],2)
        self.assertEqual(records['G'][0]['raw']['text'],'```json\n'+original+'\n```')
        self.assertEqual(set(metrics['ranking']['identity_oracle']['accuracy']),{'I','IN'})
        self.assertNotIn('I',metrics['ranking']['anonymous']['accuracy'])
        self.assertEqual(metrics['comparisons']['F_G']['right_to_wrong'],1)
        self.assertEqual(metrics['comparisons']['F_G']['pairs']['right_to_wrong'],1)

if __name__=='__main__':unittest.main()
