"""Check that error-group expansion contains exact public paired questions."""
import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "expansion",
    Path(__file__).resolve().parents[1] / "scripts/annotation/prepare_human_tool_review_expansion.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExpansionTests(unittest.TestCase):
    def test_exact_group_and_pairs(self):
        queue = []
        for image in ("a", "b", "c"):
            for frame in ("body", "screen"):
                queue.append(dict(id=f"{image}_{frame}", pair_id=image, image=f"/{image}.jpg", image_sha256=image, question=f"q {frame}"))
        plan = dict(groups=[dict(group=1, member_image_sha256=["a", "c"])])
        rows = module.build_rows(queue, plan, [1])
        self.assertEqual([r["image_sha256"] for r in rows], ["a", "c"])
        self.assertTrue(all(len(r["questions"]) == 2 for r in rows))
        self.assertTrue(all("semantic_answer" not in r for r in rows))

    def test_missing_member_is_rejected(self):
        queue = [dict(id="a_body", pair_id="a", image="/a.jpg", image_sha256="a", question="q")]
        plan = dict(groups=[dict(group=1, member_image_sha256=["a"])])
        with self.assertRaises(AssertionError):
            module.build_rows(queue, plan, [1])


if __name__ == "__main__":
    unittest.main()
