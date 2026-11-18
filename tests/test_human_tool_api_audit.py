"""Validate exact success and failure invariants for human tool API output."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from mirrorframe.io import sha256


spec = importlib.util.spec_from_file_location(
    "tool_audit",
    Path(__file__).resolve().parents[1] / "scripts/annotation/audit_human_tool_api_run.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ToolAuditTests(unittest.TestCase):
    def row(self, image):
        return dict(id="q", question="where?", image=str(image), image_sha256=sha256(image))

    def test_valid_success_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jpg"
            view = root / "view.png"
            source.write_bytes(b"source")
            view.write_bytes(b"view")
            row = self.row(source)
            identity = dict(question_id="q", question="where?", image_sha256=row["image_sha256"])
            module.validate_result(row, dict(question_id="q", input_identity=identity, status="ok", image=str(view), proposed_image=str(view), proposed_image_sha256=sha256(view), failure=None, evidence_verified=False))
            module.validate_result(row, dict(question_id="q", input_identity=identity, status="unavailable", image=str(source), failure="audit_rejected", evidence_verified=False))

    def test_rejects_wrong_identity_and_fake_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jpg"
            source.write_bytes(b"source")
            row = self.row(source)
            identity = dict(question_id="q", question="different", image_sha256=row["image_sha256"])
            bad = dict(question_id="q", input_identity=identity, status="unavailable", image=str(source), failure="x", evidence_verified=False)
            with self.assertRaises(AssertionError):
                module.validate_result(row, bad)
            bad["input_identity"] = dict(question_id="q", question="where?", image_sha256=row["image_sha256"])
            bad["image"] = str(root / "missing.jpg")
            with self.assertRaises(AssertionError):
                module.validate_result(row, bad)


if __name__ == "__main__":
    unittest.main()
