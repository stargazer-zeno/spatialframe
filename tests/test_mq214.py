"""Check eligibility limits and guard against treating proxy groups as identity."""
import unittest
from mq214_coverage import coverage


def row(uid, image, family="human2", question="q", source="s", part="hand"):
    return dict(uid=uid, pixel=image, sha=image, family=family, question=question,
                source=source, legacy=uid, primary=source, near=source, wording="w",
                combined="c", part=part)


class Coverage(unittest.TestCase):
    def test_one_source_is_not_one_image(self):
        r = coverage([row("a", "i"), row("b", "j", question="other", part="foot")])
        self.assertEqual(r["human_groups"]["source"]["distinct_pixels"], 1)
        self.assertEqual(r["human_groups"]["near"]["distinct_routes"], 1)
        self.assertEqual(r["eligible_groups"], 0)
        self.assertIsNone(r["full_minus_m"])

    def test_animal_duplicate_does_not_support_human_evaluation(self):
        r = coverage([row("a", "i", "animal4"), row("b", "i", "animal4"), row("c", "j")])
        self.assertEqual(r["all_images"]["pixel"]["pairs"], 1)
        self.assertEqual(r["same_person_pair_upper_bound"], 0)
        self.assertEqual(r["excluded_nonhuman"], 2)

    def test_same_pixels_require_identity_review(self):
        rows = [row("a", "i"), row("b", "i", question="other"), row("c", "i")]
        rows[1]["sha"] = "different encoding"
        r = coverage(rows)
        self.assertEqual(r["human_groups"]["sha"]["pairs"], 1)
        self.assertEqual(r["same_person_pair_upper_bound"], 3)
        self.assertEqual(r["human_groups"]["pixel"]["distinct_prompts"], 1)
        self.assertIsNone(r["eligible_groups"])
        self.assertFalse(r["outcomes_read"])

    def test_repeated_prompt_does_not_prove_two_questions(self):
        r = coverage([row("a", "x"), row("b", "x")])
        self.assertEqual(r["human_groups"]["pixel"]["distinct_prompts"], 0)
        self.assertIsNone(r["eligible_questions"])

    def test_cross_family_overlap(self):
        r = coverage([row("a", "i"), row("b", "i", "animal2")])
        self.assertEqual(r["excluded_human_singleton"], 1)
        self.assertEqual(r["eligible_questions"], 0)
