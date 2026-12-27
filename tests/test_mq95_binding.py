"""Offline synthetic checks for MQ95 provenance, leakage and paired inference.

python -B -m unittest discover -s tests -p 'test_mq95*.py' -v
No official question, answer or weights are required.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq94_panels import Row, held
from mq95_frame import frame, combinations
from mq95_extract import answer, blind, fingerprint, geometry, profile, risk
from mq95_model import by_mode, linear, memorized, question_cues
from mq95_score import interval, macro, pair_stats, pure
from mq95_risk import summarize
from mq95_check import features, split


def sample(b="b", f=1, mode="verify", mask="m", flags=7):
    return Row("a", b, mode, "X", flags, f, b, mask, "X")


def links(rows):
    return list(combinations(frame([(i, "im", r) for i, r in enumerate(rows)]), {"seen"}))


def example(text="Is a cat left of a lamp?"):
    q = dict(question=text, annotations={"question": {"2": "a", "6": "b"}})
    return blind(q, ("im", *sample()), {"im": [100, 100, {"a": [25], "b": [75]}]})


class Membership(unittest.TestCase):
    def test_no_status_leak(self):
        self.assertEqual(links([sample(), sample("c")]), [["im", "verify", 0, 0, 1, 1]])

    def test_missing_gap_or_unique_name(self):
        for invalid in range(7):
            self.assertFalse(links([sample(), sample("c", flags=invalid)]))

    def test_do_not_filter_on_ordering(self):
        self.assertEqual(links([sample(flags=31), sample("c", flags=7)]),
                         links([sample(flags=7), sample("c", flags=7)]))

    def test_format_and_template(self):
        for r in (sample("c", mode="choose"), sample("c", mask="q"), sample("c", f=0), sample()):
            self.assertFalse(links([sample(), r]))

    def test_repetition(self):
        self.assertEqual(len(links([sample(), sample(), sample("seen")])), 2)
        self.assertEqual(links([sample(), sample("seen")])[0][-1], 0)

    def test_image_hash(self):
        self.assertEqual([split(str(i)) for i in range(200)], [held(str(i)) for i in range(200)])


class Exposure(unittest.TestCase):
    def test_ambiguous(self):
        self.assertEqual(answer("choose", "yes"), 0)
        self.assertEqual(answer("verify", "Left"), 0)
        self.assertEqual(answer("choose", "right"), -1)
        self.assertEqual(answer("verify", "Yes"), 1)

    def test_choice_order(self):
        self.assertEqual(question_cues([fingerprint("left"), fingerprint("right")]), (1, -1))
        self.assertEqual(question_cues([fingerprint("bright")]), (0, 0))
        self.assertEqual(question_cues([fingerprint("right")]*2), (0, 0))
        self.assertEqual(geometry("choose", "rl", True), 1)
        self.assertEqual(geometry("choose", "lr", True), 1)

    def test_geometry(self):
        self.assertEqual(geometry("verify", "l", True), 1)
        self.assertEqual(geometry("verify", "r", True), -1)
        self.assertEqual(geometry("verify", "r", False), 1)
        self.assertEqual(geometry("verify", "lr", True), 0)
        self.assertEqual(geometry("choose", "rlr", True), 0)

    def test_between(self):
        a, b, cue = profile("is left hand right of a chair", {"1:3": "l", "6": "r"})
        self.assertEqual(cue, "r")
        self.assertEqual(a[0], fingerprint("left hand"))

    def test_purity(self):
        a = example()
        self.assertTrue(pure(a, example("Is a cat left of a door?"), 0))
        self.assertFalse(pure(a, example("Is a cat left of the door?"), 0))
        self.assertFalse(pure(a, example("Is a dog left of a door?"), 0))
        self.assertFalse(pure(a, a, 1))

    def test_keep_risk_out(self):
        q = dict(question="Is a cat left of a lamp?", annotations={"question": {"2": "a", "6": "b"}},
                 answer="no", semantic=[{"argument": "a,to the right of,s (-)"}], types={"detailed": "z"})
        self.assertEqual(risk(q), ["s", "r", "z"])
        x = blind(q, ("im", *sample()), {"im": [100, 100, {"a": [25], "b": [75]}]})
        self.assertEqual(x, example())
        self.assertFalse({"semantic", "answer", "types"} & x.keys())

    def test_rates(self):
        a = {m: defaultdict(Counter) for m in ("verify", "choose")}
        for v in a.values():
            v["raw"].update({1: 75, -1: 25})
            v["dual"].update({1: 30, -1: 10})
        a["verify"]["dual"][-1] = 0
        s = summarize(a)
        self.assertEqual(s["choose"]["gap"], 0)
        self.assertAlmostEqual(s["verify"]["gap"], .4)


class Baselines(unittest.TestCase):
    def test_memory(self):
        p = memorized(["z", "z", "f", "u"], [0, 1, 2], {0: 1, 1: -1, 2: -1}, -1)
        self.assertEqual(p, [1, 1, -1, -1])

    def test_held_vocabulary(self):
        a, w, _ = linear(["hello x1", "goodbye x2", "yellow z3"], [0, 1], {0: 1, 1: -1})
        b, v, _ = linear(["hello x1", "goodbye x2", "other"], [0, 1], {0: 1, 1: -1})
        np.testing.assert_allclose(w, v)
        self.assertEqual(len(v), 7)
        self.assertEqual(a.tolist(), b.tolist())

    def test_binary(self):
        self.assertEqual(features(dict(seen_words=["ab", "ab", "ab"])), {"ab", "ab ab"})

    def test_isolation(self):
        q = {i: example() for i in range(3)}
        for i in q:
            q[i]["im"] = next(str(j) for j in range(100) if held(str(j)) == (i == 2))
        t = by_mode(q, {0: -1, 1: 1}, "verify")[1]
        q[2].update(geo=-1, objects=["b", "c"], template="new", mentions=["a", "c"])
        y = by_mode(q, {0: -1, 1: 1}, "verify")[1]
        self.assertEqual(int(y[2, 5]), int(t[2, 5]))
        self.assertNotEqual(int(y[2, 6]), int(t[2, 6]))

    def test_reject_fit_leak(self):
        q = {i: example() for i in range(2)}
        q[1]["im"] = next(str(i) for i in range(100) if held(str(i)))
        with self.assertRaises(ValueError):
            by_mode(q, {0: 1, 1: -1}, "verify")


class Aggregation(unittest.TestCase):
    def test_one_vote_per_image(self):
        _, m = macro(np.array([[1.], [1.], [0.]]), ["a", "a", "b"])
        self.assertEqual(m.mean(), .5)

    def test_bootstrap(self):
        np.testing.assert_allclose(interval(np.ones((2, 2))), 100.)

    def test_unknown_and_repeat(self):
        ids = np.array(["A", "B"])
        y = np.array([[1, -1], [0, 1]])
        a = np.array([[1, 1, 1], [1, 1, 0]])
        b = np.array([[1, 1, -1], [1, 1, 1]])
        f = np.ones(2, bool)
        result = pair_stats(ids, y, a, b, f, f, f, ~f, ("majority", "linear", "boxes"))
        self.assertEqual(result["views"]["all"]["both"]["boxes"], .5)
        self.assertEqual(result["views"]["all"]["both"]["repeat_box"], 0.)
        self.assertEqual(result["misses"], 1)
        self.assertEqual(result["single"]["boxes"], .75)
        self.assertEqual(result["views"]["same"]["images"], 0)
