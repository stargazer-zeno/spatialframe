"""Check class-balance diagnostics on known biased and invalid predictions.

Usage: unittest discovery; imports the analysis script without model inference.
Protects against treating majority-side accuracy as balanced anatomical ability.
"""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('sft_analysis',Path(__file__).resolve().parents[1]/'scripts/analyze_assisted_sft.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ClassBiasTests(unittest.TestCase):
    def test_constant_majority_is_only_half_balanced(self):
        result=module.class_metrics(['left']*8+['right']*2,['left']*10)
        self.assertEqual(result['balanced_accuracy'],0.5)
        self.assertEqual(result['recall'],{'left':1.0,'right':0.0})

    def test_invalid_answers_remain_in_denominator(self):
        result=module.class_metrics(['left','left','right','right'],['left',None,'right','unknown'])
        self.assertEqual(result['balanced_accuracy'],0.5)
        self.assertEqual(result['confusion']['left']['None'],1)


if __name__=='__main__':unittest.main()
