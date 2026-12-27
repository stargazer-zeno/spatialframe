"""MQ92 synthetic tests for position binding, input isolation and the training diagnostic.

python -B -m unittest discover -s tests -p 'test_mq92*.py' -v
All tests run on CPU without research data, model weights or network access.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq92_slots import assign, specs, grids, windows, geometry, pictures
from mq92_backend import pack, expanded
from mq92_check import grid, recount, refit
from mq92_decode import decisions
from mq92_fit import split, ridge, rotate, diagnostics, predict
from mq92_score import gates, table
from mq91_stats import interval


def row():
    return dict(i=23, xy=[[24, 70], [90, 70]], photo=dict(size=[128, 128], sha="0"*64),
                options=["A. Left", "B. Right"], question="Which hand is holding a cup?",
                wrong="Which hand is raised?", h=-1, part="hand", donor=2, dy=-32)


def raw(r):
    keys = [k for k, _, _ in specs(r)]
    z = np.zeros((len(keys), 10))
    z[0::2, 8] = 2
    z[1::2, 6] = 3
    return dict(i=r["i"], keys=keys, tiles=1, views=6, calls=4, tokens=[400]*len(keys),
                padded=400*len(keys), logits=z.tolist())


def prior():
    return dict(i=23, pred={"D": -1, "LQ": -1, "EQ": -1}, strength={"D": [-2, -2]})


class RegionTests(unittest.TestCase):
    def test_row_major_over_tiles(self):
        r = row()
        r["photo"]["size"] = [896, 448]
        r["xy"] = [[447, 64], [895, 447]]
        w = windows(r["xy"], r["photo"]["size"])
        self.assertEqual(w, grid(r))
        self.assertEqual(w[0][3:6], [46, 47, 288])
        self.assertEqual(w[1][-1], 511)
        self.assertTrue(geometry(w, [])["cross"])

    def test_order_reconstruction(self):
        for w, h in [(448, 896), (1632, 1224), (1200, 800), (518, 520), (200, 1200)]:
            r = row()
            r["photo"]["size"] = [w, h]
            for x in range(0, w//2, 14):
                r["xy"] = [[x, h//3], [w-1-x, h//2]]
                self.assertEqual(grids(r)[0], grid(r))
                self.assertEqual(grids(r)[1], grid(r, -32))

    def test_overlap_retained(self):
        w = windows([[0, 0], [1, 1]], [128, 128])
        self.assertEqual(geometry(w, [])["overlap"], 9)
        self.assertEqual(w[0][4], 17)
        self.assertIsNone(geometry(w, [])["moved_overlap"])

    def test_order_and_bounds(self):
        for pts in ([[3, 1], [1, 2]], [[0, -1], [1, 1]], [[1, 8], [2, 10]]):
            with self.assertRaises(ValueError):
                windows(pts, (10, 10))

    def test_shift_only_changes_window(self):
        w, t = grids(row())
        for swap in (0, 1):
            self.assertEqual(assign("T", swap, w, t)[:2], assign("C", swap, w, t)[:2])
            self.assertNotEqual(assign("T", swap, w, t)[2], assign("C", swap, w, t)[2])
            self.assertEqual(assign("W", swap, w, t), assign("C", swap, w, t))
            self.assertEqual(assign("K", swap, w, t), assign("T", swap, w, t))

    def test_no_donor(self):
        r = dict(row(), donor=None, wrong=None)
        self.assertEqual(len(specs(r)), 10)
        w, t = grids(r)
        with self.assertRaises(ValueError):
            assign("T", 0, w, t)

    def test_prompt_fixed(self):
        jobs = specs(row())
        self.assertEqual(len(jobs), 18)
        for swap in (0, 1):
            orig = {p for k, s, p in jobs if s == swap and k in "CXMRGT"}
            wrong = {p for k, s, p in jobs if s == swap and k in "WJK"}
            self.assertEqual((len(orig), len(wrong)), (1, 1))
            line = orig.pop()
            self.assertEqual(line.replace(row()["question"], row()["wrong"]), wrong.pop())
            self.assertIn("Red marks the person's "+("left" if swap else "right")+" hand.", line)

    def test_color_swap_moves_region(self):
        w, t = grids(row())
        for swap in (0, 1):
            c = assign("C", swap, w, t)
            x = assign("X", swap, w, t)
            self.assertEqual(c[2][0], w[swap])
            self.assertEqual(c[2], x[2][::-1])
            self.assertEqual(c[:2], x[:2])
            self.assertEqual(c[2], assign("X", 1-swap, w, t)[2])

    def test_marker_and_neutral_images(self):
        from PIL import Image
        r = row()
        a = pictures(Image.new("RGB", (128, 128), "green"), r)
        b = pictures(Image.new("RGB", (128, 128), "purple"), r)
        self.assertEqual([im.tobytes() for im in a[3:]], [im.tobytes() for im in b[3:]])
        self.assertNotEqual(a[0].tobytes(), a[1].tobytes())
        for ix, center in enumerate((24, 90)):
            region = (center-9, 61, center+10, 80)
            for swap in (0, 1):
                colors = {rgb for _, rgb in a[1+swap].crop(region).getcolors()}
                red, blue = (255, 24, 24), (24, 64, 255)
                self.assertIn(blue if ix ^ swap else red, colors)
                self.assertNotIn(red if ix ^ swap else blue, colors)

    def test_slot_expansion(self):
        class Template:
            roles = ["user", "assistant"]

            def copy(self):
                return Template()

            def append_message(self, role, text):
                if text:
                    self.body = text

            def get_prompt(self):
                return self.body+"\nassistant\n"
        seq = expanded(Template(), "Which hand?", 5)
        self.assertEqual(seq.count("<IMG_CONTEXT>"), 1298)
        self.assertLess(seq.index("Red region"), seq.index("Blue region"))
        self.assertTrue(seq.endswith("Which hand?\nassistant\n"))
        with self.assertRaises(ValueError):
            expanded(Template(), "Try <image>", 1)

    def test_packed_values(self):
        import torch
        w, t = grids(row())
        vis = torch.arange(6*256, dtype=torch.float32).reshape(6, 256, 1)
        a = pack(vis, "C", 0, w, t)
        b = pack(vis, "X", 0, w, t)
        self.assertTrue(torch.equal(a[:256], vis[1]))
        self.assertTrue(torch.equal(a[-18:-9], vis[0][w[0]]))
        self.assertTrue(torch.equal(a[-9:], b[-18:-9]))
        self.assertTrue(torch.equal(pack(vis, "M", 0, w, t), (a+b)/2))
        self.assertTrue(torch.equal(pack(vis, "G", 1, w, t)[-9:], vis[3][w[0]]))
        self.assertTrue(torch.equal(pack(vis, "R", 1, w, t)[-9:], vis[2][w[0]]))


class DecodeTests(unittest.TestCase):
    def test_orientation(self):
        r = row()
        first = decisions(r, prior(), raw(r))
        second = decisions(dict(r, h=1), prior(), raw(r))
        self.assertEqual(first["pred"]["C"], -1)
        self.assertEqual(second["pred"]["C"], 1)
        self.assertEqual(first["pred"]["D"], second["pred"]["D"])

    def test_tie(self):
        r = row()
        cap = raw(r)
        cap["logits"][0] = cap["logits"][1]
        self.assertEqual(decisions(r, prior(), cap)["pred"]["C"], 0)

    def test_token_mismatch(self):
        r = row()
        cap = raw(r)
        cap["tokens"][4] += 1
        cap["padded"] += 1
        with self.assertRaisesRegex(ValueError, "budget"):
            decisions(r, prior(), cap)

    def test_swapped_rows(self):
        r = row()
        for k, change in [("i", 100), ("keys", ["X"]), ("views", 5)]:
            with self.assertRaises(ValueError):
                decisions(r, prior(), dict(raw(r), **{k: change}))

    def test_fallback(self):
        d = decisions(dict(row(), xy=[]), prior(), None)
        self.assertEqual(set(d["pred"].values()), {-1})
        self.assertNotIn("W", d["pred"])
        with self.assertRaises(ValueError):
            decisions(row(), prior(), None)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(94)
        self.f = np.repeat(np.arange(4), 18)
        self.p = np.tile(np.repeat(["hand", "leg", "foot"], 6), 4)
        self.y = self.rng.choice([-1, 1], size=len(self.f))
        self.values = {k: self.rng.normal(size=len(self.f)) for k in "ECXMRG"}

    def test_leak_detection(self):
        rows = [dict(fold=k, group=k, photo=dict(sha=str(k)), question=str(k)) for k in range(4)]
        self.assertEqual(split(rows).tolist(), [0, 1, 2, 3])
        for item in [dict(group=3), dict(question="3?"), dict(photo=dict(sha="3"))]:
            with self.assertRaises(ValueError):
                split([dict(rows[0], **item)]+rows[1:])

    def test_turn(self):
        order = np.arange(len(self.f))
        s = rotate(order, self.f, self.p)
        np.testing.assert_equal(self.f[s], self.f)
        np.testing.assert_equal(self.p[s], self.p)
        np.testing.assert_equal(np.sort(s), order)
        self.assertFalse(np.any(order == s))

    def test_fit_uses_train_scale(self):
        x = np.arange(12, dtype=float).reshape(6, 2)
        _, b = ridge(x, np.ones(6), np.full((2, 2), -999))
        self.assertEqual(b["center"], [5, 6])
        self.assertEqual(b["weights"], [0, 0])

    def test_constant_input(self):
        y, _ = ridge(np.ones((6, 2)), np.array([1]*5+[-1]), np.zeros((2, 2)))
        np.testing.assert_allclose(y, 2/3)

    def test_no_answer_leakage(self):
        a = predict(self.values, self.y, self.f, self.p)[0]
        changed = np.where(self.f == 3, -self.y, self.y)
        b = predict(self.values, changed, self.f, self.p)[0]
        for k in a:
            np.testing.assert_equal(a[k][self.f == 3], b[k][self.f == 3])

    def test_independent_solver(self):
        rows = [dict(group=i, fold=int(f), part=p, question=str(i), photo=dict(sha=str(i)))
                for i, (f, p) in enumerate(zip(self.f, self.p))]
        g = np.arange(len(rows))//2
        report, saved = diagnostics(rows, self.values, self.y, g, self.f >= 0, self.y)
        scores = [dict(zip(self.values, values)) for values in zip(*self.values.values())]
        out = refit(scores, rows, self.y, saved, report, g)
        self.assertLess(out["max_abs"], 1e-10)

    def test_interaction_order(self):
        y = np.ones(8, int)
        v = dict(C=y, W=y, X=-y, J=y, T=-y, K=-y, E=y)
        a = table(v, y, np.arange(len(y)), y > 0)
        self.assertEqual(a["binding"]["interaction"]["net"], 8)
        self.assertEqual(a["shift"]["interaction"]["net"], 0)

    def test_missing_control_fails(self):
        overall = {"C_E": dict(lower_positive=True, net=1)}
        block = dict(**overall, binding=dict(interaction=dict(lower_positive=True, net=1)),
                     shift=dict(placement=dict(net=1)))
        paired = {"C_"+k: dict(net=1) for k in "XMGR"}
        self.assertTrue(gates(overall, paired, block, block)["keep"])
        paired["C_R"]["net"] = 0
        self.assertFalse(gates(overall, paired, block, block)["keep"])

    def test_resample(self):
        x = np.array([1, 1, 1, -1, 0, -1])
        g = np.array([3, 3, 3, 6, 6, 8])
        ref = interval(x, g)
        self.assertFalse(recount(x, g, ref))
        with self.assertRaises(ValueError):
            recount(-x, g, ref)


if __name__ == "__main__":
    unittest.main()
