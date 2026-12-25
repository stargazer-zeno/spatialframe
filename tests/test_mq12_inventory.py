"""Original-question inventory tests. Run unittest discover -s tests -p test_mq12_inventory.py."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq12_inventory import inventory, parse
from mq12_controls import compare, view_index


def row(view, side, letter):
    return dict(id=f"among_{view}_{side}", images=[f"folder/{i}.jpg" for i in range(4)],
                question=f"From the viewpoint presented in image {view}, what is to the {side} of the cup? "
                         "A. Plate B. Spoon C. Fork D. Basket", gt_answer=letter)


class Inventory(unittest.TestCase):
    def test_reordering(self):
        x = row(1, "left", "A")
        y = row(1, "left", "B")
        y["question"] = y["question"].replace("Plate B. Spoon", "Spoon B. Plate")
        self.assertEqual(parse(x), parse(y))
        y["images"].reverse()
        self.assertNotEqual(parse(x), parse(y))

    def test_pairing_is_privileged(self):
        self.assertTrue(compare(-2, -1, 0)["joint_correct"])
        self.assertFalse(compare(-2, -1, 0)["strict"])
        self.assertTrue(compare(2, -1, 1)["strict"])
        self.assertTrue(compare(2, 2, 1)["tied"])

    def test_matching(self):
        rows = [row(v,s,c) for v, ab in [(1, "AB"), (3, "BA")] for s,c in zip(("left","right"), ab)]
        rows.append(row(4, "left", "D"))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"raw"
            path.mkdir()
            (path/"MindCube_train.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            report = inventory(Path(d))
            self.assertEqual(view_index(Path(d))["opposite_same"], 2)
        self.assertEqual(report["counts"]["crossed"], 1)
        self.assertEqual(report["counts"]["double_preserves"], 2)
        self.assertEqual(report["counts"]["usable_original_rows"], 4)
        self.assertEqual(report["verified_images"], 0)
