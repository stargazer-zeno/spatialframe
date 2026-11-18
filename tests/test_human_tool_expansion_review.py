"""Tests for immutable full-group human tool review binding."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "review", Path(__file__).resolve().parents[1] / "scripts/annotation/compile_human_tool_expansion_review.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExpansionReviewTests(unittest.TestCase):
    def test_decision_set_must_be_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expansion = root / "expansion"
            run = root / "run"
            expansion.mkdir()
            (run / "api_v1/items/q").mkdir(parents=True)
            source = root / "image.jpg"
            source.write_bytes(b"image")
            image_hash = module.sha256(source)
            queue = {"group": 1, "pair_id": "p", "image": str(source), "image_sha256": image_hash, "questions": [{"question_id": "q", "question": "question"}]}
            module.core.jsonl(expansion / "queue.jsonl", [queue])
            module.core.atom(expansion / "config.json", {"queue_sha256": module.sha256(expansion / "queue.jsonl"), "source_run": str(run), "groups": [1], "images": 1, "questions": 1})
            with self.assertRaises(AssertionError):
                module.compile_review(expansion, {"reviewed_at": "now", "decisions": []})

    def test_unavailable_result_binds_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expansion = root / "expansion"
            run = root / "run"
            item = run / "api_v1/items/q"
            expansion.mkdir()
            item.mkdir(parents=True)
            source = root / "image.jpg"
            source.write_bytes(b"image")
            image_hash = module.sha256(source)
            queue = {"group": 1, "pair_id": "p", "image": str(source), "image_sha256": image_hash, "questions": [{"question_id": "q", "question": "question"}]}
            module.core.jsonl(expansion / "queue.jsonl", [queue])
            module.core.atom(expansion / "config.json", {"queue_sha256": module.sha256(expansion / "queue.jsonl"), "source_run": str(run), "groups": [1], "images": 1, "questions": 1})
            module.core.atom(item / "result.json", {"question_id": "q", "status": "unavailable", "image": str(source), "input_identity": {"question_id": "q", "question": "question", "image_sha256": image_hash}})
            report = module.compile_review(expansion, {"reviewed_at": "now", "decisions": [{"question_id": "q", "decision": "fallback_verified", "note": "safe"}]})
            self.assertEqual(report["outcomes"]["fallback_verified"], 1)
            self.assertEqual(report["records"][0]["observed_image_sha256"], image_hash)


if __name__ == "__main__":
    unittest.main()
