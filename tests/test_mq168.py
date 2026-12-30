"""Synthetic tests of MQ168. Run with unittest discovery, no stored reference.

Exercise signed interventions, native answer rotation, paired effects, and
shared errors. Never call a production evaluation or an archive reader.
"""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq145_pairs import MODELS
from mq167_policy import NAMES
from mq168_policy import METHODS, OTHERS, predict, encode, optimal
from mq168_score import hits, validate, evaluate
from mq168_audit import joint, paired, verify_measured
from mq168_overlap import links, KEYS

same = np.testing.assert_array_equal


def priority(depth=False):
    names = NAMES if depth else NAMES[1:]
    return {key:dict(order=[(k, 1) for k in names]) for key in ("learned", "learned_s")}


def case():
    rows = [
        dict(uid="p", key="a", sha="s", options=["A. Left", "B. Right"], family="human2"),
        dict(uid="q", key="b", sha="s", options=["A. Left", "B. Right"], family="human2"),
        dict(uid="r", key="c", sha="t", options=["A. i", "B. j", "C. k", "D. l"], family="animal4"),
    ]
    refs = [dict(id=r["key"], n=len(r["options"]), family=r["family"], answer=a)
            for r, a in zip(rows, "BAB")]
    choices = ("BA", "AB", "BADC")
    circular = [dict(id=r["key"], shift=j, prediction=v)
                for r, letters in zip(rows, choices) for j, v in enumerate(letters)]
    old = dict(original=[r for r in circular if not r["shift"]], circular=circular)
    z = dict(active=np.array([True, True, False]), kind=np.array(["geometry", "depth", "native"]),
             triples=np.zeros((3, len(METHODS), 3), int))
    z["triples"][:2, :, 2] = [[1], [-1]]
    z["triples"][0, 1, 2] = -1
    files = {m:{k:encode(rows, old, z["active"], z["triples"][:, i, 2])
                for i,k in enumerate(METHODS)} for m in MODELS}
    return rows, refs, old, z, files


class Transfer(unittest.TestCase):
    def test_five_contrasts(self):
        cells = {"geometry_leg":priority()}
        v = predict([0, 1, -1, 0, 0, 0, 0, 0], "bend", -1, "geometry_leg", cells)
        same(v[:, 2], [1, -1, 1, -1, 1, -1])

    def test_camera_sign(self):
        cells = {"depth_leg":priority(True)}
        v = predict([-1, 1, 0, 0, 0, 0, 0, 0], "camera", -1, "depth_leg", cells)
        same(v[:, 2], [1, 1, -1, -1, -1, 1])

    def test_missing_measurement_rejected(self):
        with self.assertRaises(ValueError):
            predict([0, 1, 0, 0, 0, 0, 0, 0], "bend", 1, "geometry_leg", {})

    def test_train_tie_order(self):
        x = np.ones((2, 2), int)
        self.assertEqual(optimal(x, np.array([1,-1]), [1,2])["order"], [["height",1],["bend",1]])

    def test_letters_and_unaffected_answers(self):
        rows, refs, old, z, f = case()
        self.assertEqual(f["q4"]["Full"], old)
        got = f["q4"]["ordered_s"]["circular"]
        self.assertEqual("".join(r["prediction"] for r in got), "ABABBADC")
        self.assertEqual(got[2:], old["circular"][2:])

    def test_reversed_options_not_permitted(self):
        rows, _, old, z, _ = case()
        rows[0]["options"] = ["A. Right","B. Left"]
        with self.assertRaises(ValueError):
            encode(rows, old, z["active"], z["triples"][:,0,2])

    def test_no_replacement_outside_route(self):
        rows, _, old, z, _ = case()
        with self.assertRaises(ValueError):
            encode(rows, old, z["active"], np.array([1,-1,-1]))

    def test_bad_uid_and_shift(self):
        for field in ("shift","id"):
            rows, _, old, z, _ = case()
            old["circular"][2][field] = 7
            with self.assertRaises(ValueError):
                encode(rows, old, z["active"], z["triples"][:,0,2])

    def test_tamper_late_shift(self):
        rows, _, _, z, files = case()
        files["q8"]["ordered"]["circular"][-1]["prediction"] = ""
        with self.assertRaises(ValueError):
            validate(rows, z, files)

    def test_cycle_blank_and_common_error(self):
        rows, refs, old, z, files = case()
        for m in MODELS:
            for k in METHODS:
                files[m][k]["circular"][-1]["prediction"] = "" if m == "iv" else "B"
        validate(rows, z, files)
        _, x = evaluate(rows, z, files, refs)
        s = joint(rows, x["circular"], x["circular_answered"])
        self.assertEqual(s["Full"]["unhit"], 1)
        self.assertEqual(s["Full"]["wrong"], 0)
        self.assertEqual(s["ordered_s"]["wrong"], 1)
        self.assertEqual(s["ordered_s"]["blank_by_model"], [0,0,1])
        self.assertEqual(x["original"][:,0,0].sum(), 3)

    def test_original_and_circular(self):
        rows, refs, _, z, files = case()
        validate(rows, z, files)
        t, x = evaluate(rows, z, files, refs)
        same(x["original"], x["circular"])
        self.assertEqual(t["circular"]["iv"]["Full"]["correct"], 3)
        self.assertEqual(t["original"]["q8"]["ordered_s"]["by_family_correct"]["human2"], 1)

    def test_missing_reference(self):
        rows, refs, old, *_ = case()
        with self.assertRaises(ValueError):
            hits(rows, refs[:-1], old["original"], False)

    def test_historical_recount(self):
        rows, refs, _, z, files = case()
        _, x = evaluate(rows, z, files, refs)
        trace = {r["uid"]:dict(sha=r["sha"], unhit=[], wrong=[]) for r in rows}
        verify_measured(rows, z, files, trace, "synthetic", x["original"])
        bad = copy.deepcopy(trace)
        bad["p"]["unhit"] = ["Full"]
        with self.assertRaises(AssertionError):
            verify_measured(rows, z, files, bad, "synthetic", x["original"])

    def test_group_cancellation(self):
        delta = np.array([[1]*5,[-1]*5,[1]*5])
        r = paired(delta, ["x","x","y"], True)
        self.assertEqual(r["groups"], 2)
        for k in OTHERS:
            v = r["comparisons"][k]
            self.assertEqual((v["p"],v["holm"],v["leave"]), (1.,1.,[0,1]))

    def test_graph_overlap_distinct_from_exact(self):
        item = {k:"q" for k in KEYS}
        out = links([item], [dict(item,sha="a",pixel="b",question="c",prompt="d")])
        self.assertTrue(out["combined"][0])
        self.assertFalse(out["sha"][0] or out["question"][0])
