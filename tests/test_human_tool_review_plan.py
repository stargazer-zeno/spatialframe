"""Check source-level, seeded visual sampling for missing human tools."""
import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "review_plan",
    Path(__file__).resolve().parents[1] / "scripts/annotation/freeze_human_tool_review_plan.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReviewPlanTests(unittest.TestCase):
    def test_pairs_are_sampled_as_one_source(self):
        rows = []
        for i in range(21):
            for frame in ("body", "screen"):
                rows.append(
                    dict(
                        id=f"q{i}_{frame}",
                        pair_id=f"p{i}",
                        image=f"/images/{i}.jpg",
                        image_sha256=f"hash{i}",
                    )
                )
        plan = module.make_plan(rows)
        self.assertEqual(plan["images"], 21)
        self.assertEqual(plan["questions"], 42)
        self.assertEqual(len(plan["groups"]), 2)
        self.assertTrue(all(len(g["sample_question_ids"]) == 2 for g in plan["groups"]))
        self.assertEqual(len(plan["groups"][0]["member_image_sha256"]), 20)
        self.assertEqual(len(plan["groups"][1]["member_image_sha256"]), 1)

    def test_rejects_incomplete_pair(self):
        with self.assertRaises(AssertionError):
            module.make_plan([dict(id="q", pair_id="p", image="i", image_sha256="h")])


if __name__ == "__main__":
    unittest.main()
