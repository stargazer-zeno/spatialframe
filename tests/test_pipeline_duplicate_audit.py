"""Check crop retrieval geometry and rejection using deterministic synthetic texture.

Run with unittest discovery. No dataset labels or model predictions are used.
"""
import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location('duplicate_audit', Path(__file__).parents[1] /
    'scripts/annotation/audit_pipeline_1k_duplicates.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class DuplicateAuditTests(unittest.TestCase):
    def test_crop_and_mirror_geometry(self):
        rng = np.random.default_rng(20260920)
        image = rng.integers(0, 256, (380, 420), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (3, 3), 0)
        crop = image[30:350, 40:380]
        self.assertIsNotNone(audit.geometric_match(audit.features(crop), audit.features(image)))
        mirrored = cv2.flip(crop, 1)
        self.assertIsNotNone(audit.geometric_match(audit.features(cv2.flip(mirrored, 1)), audit.features(image)))

    def test_unrelated_or_textureless_is_not_geometry(self):
        rng = np.random.default_rng(7)
        a = rng.integers(0, 256, (300, 300), dtype=np.uint8)
        b = rng.integers(0, 256, (300, 300), dtype=np.uint8)
        self.assertIsNone(audit.geometric_match(audit.features(a), audit.features(b)))
        self.assertIsNone(audit.geometric_match(audit.features(a), audit.features(np.zeros_like(a))))
