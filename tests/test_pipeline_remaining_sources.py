"""Ensure continuation acquisition never retries or reshuffles old source attempts.

Run via unittest discovery; no network requests are made.
"""
import importlib.util
from pathlib import Path
import sys
import unittest

folder=Path(__file__).parents[1]/'scripts/annotation'
sys.path.insert(0,str(folder))
try:
    spec=importlib.util.spec_from_file_location('remaining_sources',folder/'acquire_pipeline_1k_remaining.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
finally:
    sys.path.pop(0)


class RemainingSourceTests(unittest.TestCase):
    def test_excludes_failures_and_successes_preserving_frozen_order(self):
        rows=[{'sample_id':s,'candidate_rank':i} for i,s in enumerate(['c','a','b','d'],1)]
        prior=[{'sample_id':'a','status':'failed'},{'sample_id':'c','status':'downloaded'}]
        self.assertEqual(module.remaining_rows(rows,prior),rows[2:])
        self.assertEqual(module.remaining_rows(rows,prior+rows[2:]),[])
        self.assertEqual([r['sample_id'] for r in rows],['c','a','b','d'])
