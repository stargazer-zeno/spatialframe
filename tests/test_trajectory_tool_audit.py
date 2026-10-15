"""Test rejection of corrupted tool evidence before training.

Usage: unittest discovery. Synthetic temporary records exercise audit gates;
none of these fixtures are experimental observations or human evidence.
"""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from mirrorframe.io import sha256

spec = importlib.util.spec_from_file_location('tool_audit', Path(__file__).resolve().parents[1]/'scripts/check_trajectory_tools.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ToolAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        image = Path(self.tmp.name)/'image.png'
        Image.new('RGB', (20, 20)).save(image)
        self.item = dict(sample_id='example', image=str(image), image_sha256=sha256(image))
        self.row = dict(sample_id='example', image_sha256=sha256(image), is_gold=False,
                        evidence_verified=False, status='unavailable', observations={},
                        calls=[dict(tool='locate_owner', status='ok', seconds=1.)],
                        tool_calls=1, elapsed_seconds=2., error='no valid detection',
                        view_path=str(image), crop_path=str(image), view_sha256=sha256(image),
                        crop_sha256=sha256(image), crop_metadata=None)

    def successful(self):
        row = copy.deepcopy(self.row)
        row.update(status='ok', tool_calls=3, elapsed_seconds=4.,
                   selected_owner={'box':[0,0,20,20]}, selected_target={'box':[1,2,3,4]},
                   observations=dict(subject_box=[0,0,20,20], target_box=[1,2,3,4], anonymous_anchors=[[5,6],[7,8]]))
        row.pop('error')
        row['calls'] += [dict(tool='locate_target',status='ok',seconds=1.),
                         dict(tool='pose_anchors',status='ok',seconds=1., anchors=[{'position':[5,6]},{'position':[7,8]}])]
        return row

    def test_valid_failure_and_success(self):
        audit.check_record(self.row, self.item)
        audit.check_record(self.successful(), self.item)

    def test_reject_false_provenance_and_calls(self):
        for key, value in [('evidence_verified',True), ('is_gold',True), ('tool_calls',0), ('elapsed_seconds',.5)]:
            row = copy.deepcopy(self.row); row[key] = value
            with self.assertRaises(ValueError): audit.check_record(row, self.item)

    def test_reject_failure_observations_and_wrong_fallback(self):
        row = copy.deepcopy(self.row); row['observations'] = {'target_box':[1,2,3,4]}
        with self.assertRaisesRegex(ValueError,'failure observation'): audit.check_record(row, self.item)
        other = Path(self.tmp.name)/'copy.png'; other.write_bytes(Path(self.item['image']).read_bytes())
        row = copy.deepcopy(self.row); row['view_path'] = str(other)
        with self.assertRaisesRegex(ValueError,'fall back'): audit.check_record(row, self.item)

    def test_reject_corrupted_render_and_observation(self):
        row = self.successful(); row['view_sha256'] = 'bad'
        with self.assertRaisesRegex(ValueError,'render hash'): audit.check_record(row, self.item)
        row = self.successful(); row['observations']['target_box'] = [2,3,4,5]
        with self.assertRaisesRegex(ValueError,'actual calls'): audit.check_record(row, self.item)

    def test_reject_incomplete_and_outside_geometry(self):
        row = self.successful(); row['calls'][1]['status'] = 'error'
        with self.assertRaisesRegex(ValueError,'after failure'): audit.check_record(row, self.item)
        row = self.successful(); row['observations']['target_box'] = [-1,2,3,4]
        row['selected_target']['box'] = [-1,2,3,4]
        with self.assertRaisesRegex(ValueError,'box geometry'): audit.check_record(row, self.item)
