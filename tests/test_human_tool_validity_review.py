"""Validate the strict blind question-validity response schema."""
import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "validity_review",
    Path(__file__).resolve().parents[1] / "scripts/annotation/run_human_tool_validity_review.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ValiditySchemaTests(unittest.TestCase):
    def value(self, verdict="valid", **changes):
        value = dict(verdict=verdict, owner_identifiable=True, target_identifiable=True, paired_referent_consistent=True, issue="none", reason="visible")
        value.update(changes)
        return value

    def test_valid_requires_all_positive_and_no_issue(self):
        self.assertTrue(module.valid_value(self.value()))
        self.assertFalse(module.valid_value(self.value(owner_identifiable=False)))
        self.assertFalse(module.valid_value(self.value(issue="owner_mismatch")))

    def test_invalid_or_uncertain_may_record_issue(self):
        self.assertTrue(module.valid_value(self.value("invalid", owner_identifiable=False, issue="owner_mismatch")))
        self.assertTrue(module.valid_value(self.value("uncertain", target_identifiable=False, issue="visibility_insufficient")))

    def test_extra_or_unknown_fields_are_rejected(self):
        self.assertFalse(module.valid_value(dict(self.value(), answer="left")))
        self.assertFalse(module.valid_value(self.value(issue="new_issue")))


if __name__ == "__main__":
    unittest.main()
