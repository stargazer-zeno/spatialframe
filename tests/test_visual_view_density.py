"""Check actual visible geometry counts using synthetic metadata only.

Usage: python -m unittest discover -s tests -p test_visual_view_density.py -v.
Tests shared-execution deduplication and fallback, not model inference or plots.
"""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('view_density',Path(__file__).resolve().parents[1]/'scripts/summarize_visual_view_density.py')
density=importlib.util.module_from_spec(spec);spec.loader.exec_module(density)


class ViewDensityTests(unittest.TestCase):
    def test_deduplicate_paired_questions_and_count_failed_views_as_zero(self):
        failed=dict(split='calibration', execution_key='failed', views={v:dict(
            fallback=True,point_positions=[[1,2]],edges=[[0,1]]) for v in density.VARIANTS})
        ok=dict(split='calibration', execution_key='ok', views={v:dict(
            fallback=False,point_positions=[[1,2],[3,4]],edges=[[0,1]] if v=='V4' else []) for v in density.VARIANTS})
        result=density.summarize([failed,failed,ok,ok])
        self.assertEqual(result['unique_executions'],2)
        self.assertEqual(result['by_split']['calibration']['V3']['point_count_hist'],{0:1,2:1})
        self.assertEqual(result['by_split']['calibration']['V4']['edge_count_hist'],{0:1,1:1})
        self.assertEqual(result['by_split']['calibration']['V3']['fallbacks'],1)
        self.assertEqual(result['by_split']['calibration']['V3']['mean_rendered_points'],1.)

    def test_reject_conflicting_metadata_for_shared_execution(self):
        row=dict(split='old_dev',execution_key='same',views={v:dict(
            fallback=False,point_positions=[],edges=[]) for v in density.VARIANTS})
        import copy
        changed=copy.deepcopy(row);changed['views']['V2']['point_positions']=[[1,2]]
        with self.assertRaises(ValueError):density.summarize([row,changed])


if __name__=='__main__':unittest.main()
