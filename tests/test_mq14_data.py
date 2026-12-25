"""MQ14 synthetic training groups. Run unittest discover -s tests -p test_mq14_data.py."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mq14_data as data


def sample(i=0):
    """Use a different choice rotation per cell to expose slot/semantic errors."""
    options = ("Ball", "Door", "Plant", "Wall")
    files = tuple(f"source/{n}.png" for n in range(4))
    other = tuple(f"other/{n}.png" for n in range(4))
    key = (files, "Views ", "toy car", tuple(w.lower() for w in options))
    donor = (other, "Views ", "dog", key[3])
    images = {f:dict(path=f, size=[160 if f in files else 120, 80], sha="abc", rgb="def")
              for f in files + other}
    table, gold = {}, {}
    for n, (v, side) in enumerate(data.old.CELLS):
        stem = (f"Views {data.old.ORDER}: From the viewpoint presented in image {v}, "
                f"what is to the {side} of the toy car?")
        k = (n + 1) % 4
        opts = options[k:] + options[:k]
        text = stem + " " + " ".join(f"{c}. {s}" for c, s in zip("ABCD", opts))
        rid = f"among_{v}_{side}"
        table[v, side] = rid, text, opts
        gold[rid] = (v - 1 + (2 if side == "right" else 0) - k) % 4
    return i, 0, key, table, gold, images, donor


def contexts(i=0):
    return list(data.group_rows(*sample(i)))


class Views(unittest.TestCase):
    def test_semantic_labels_and_separation(self):
        rows = contexts()
        self.assertEqual(len(rows), 184)
        self.assertEqual([y["mode"] for _, y in rows[:168:8]], list(data.MODES))
        for n, (job, label) in enumerate(rows):
            self.assertEqual(set(job), {"paths", "size", "gray", "prompt"})
            self.assertEqual(job["size"], [160, 80])
            self.assertEqual(sorted(label["ordered"]), list(range(4)))
            self.assertNotIn("among_", job["prompt"])
            if n < 168:
                self.assertEqual(len(job["paths"]), 4)
                shift = 2 if label["side"] == "right" else 0
                self.assertEqual(label["gold"], (label["source_view"] - 1 + shift) % 4)
        args = sample()
        reversed_gold = {k:(v+2)%4 for k,v in args[4].items()}
        alternate = list(data.group_rows(*args[:4], reversed_gold, *args[5:]))
        self.assertEqual([x for x, _ in rows], [x for x, _ in alternate])
        self.assertNotEqual(rows[2][1]["gold"], alternate[2][1]["gold"])

    def test_gray_and_donor_interventions(self):
        groups = {y["mode"]: x for x,y in contexts()[:168:8]}
        src = groups["full"]
        self.assertEqual(src["gray"], [])
        self.assertEqual(groups["allgray"]["gray"], [0,1,2,3])
        for n in range(4):
            for mode in ("gray", "roll", "swap"):
                ref = groups["full" if mode == "gray" else mode]
                self.assertEqual(groups[mode+str(n)], dict(ref, gray=[n]))
            alt = groups[f"donor{n}"]
            self.assertEqual(alt["prompt"], src["prompt"])
            self.assertEqual(alt["gray"], [])
            self.assertEqual(alt["size"], src["size"])
            self.assertEqual(alt["paths"][n]["path"], f"other/{n}.png")
            self.assertEqual([k for k in range(4) if alt["paths"][k] != src["paths"][k]], [n])
        self.assertEqual(groups["clear"]["prompt"],
                         src["prompt"].replace("? A.", "? " + data.CLEAR + " A."))

    def test_roll_and_swap(self):
        for i, perm in enumerate(((1,4,3,2), (3,2,1,4))):
            rows = contexts(i)
            for n, (_, original) in enumerate(rows[:8]):
                _, roll = rows[8*data.MODES.index("roll") + n]
                swapped, swap = rows[8*data.MODES.index("swap") + n]
                self.assertEqual(roll["ordered"], original["ordered"][1:] + original["ordered"][:1])
                self.assertEqual(roll["gold"], original["gold"])
                self.assertEqual(swap["ordered"], original["ordered"])
                self.assertEqual([p["path"] for p in swapped["paths"]], [f"source/{v-1}.png" for v in perm])
                source = perm[n//2]
                self.assertEqual(swap["source_view"], source)
                self.assertEqual(swap["source"], f"among_{source}_{original['side']}")
                self.assertEqual(swap["gold"], rows[(source-1)*2+n%2][1]["gold"])
                self.assertIn(f"in image {n//2+1},", swapped["prompt"])

    def test_single_uses_first_choices(self):
        rows = contexts()
        first = rows[0][1]["ordered"]
        for n,(job,label) in enumerate(rows[168:]):
            rot = n % 4
            self.assertEqual([p["path"] for p in job["paths"]], [f"source/{n//4}.png"])
            self.assertTrue(job["prompt"].startswith(
                "Which option best describes the background directly behind the toy car in this image?"))
            self.assertEqual(label["ordered"], first[rot:] + first[:rot])
            self.assertEqual(label["gold"], -1)
            self.assertEqual((label["view"],label["rotation"]), (n//4+1,rot))

    def test_reject_changed_dev_content(self):
        rows = contexts()
        public, labels = zip(*rows)
        before = [dict(paths=x["paths"],prompt=x["prompt"]) for x in public[:8]] * 6
        targets = list(labels[:8]) * 6
        for i,name in enumerate(data.old.MODES):
            if name in data.MODES:
                j = data.MODES.index(name)*8
                before[i*8:(i+1)*8] = [dict(paths=x["paths"],prompt=x["prompt"]) for x in public[j:j+8]]
                targets[i*8:(i+1)*8] = labels[j:j+8]
        data.match_dev(0,public,labels,before,targets)
        old = before[0]
        before[0] = dict(old, prompt="mutated")
        with self.assertRaisesRegex(ValueError, "MQ13 row"):
            data.match_dev(0,public,labels,before,targets)
        before[0] = old
        targets[-1] = dict(targets[-1],gold=-1)
        with self.assertRaisesRegex(ValueError, "MQ13 row"):
            data.match_dev(0,public,labels,before,targets)

    def test_odd_donor_wrap(self):
        ids = [0,0,1,1,2]
        keys = [(None,None,None,tuple(word)) for word in ("abcd","efgh","abcd","efgh","ijkl")]
        # Shift by four gives minimum lexical overlap but contaminates two groups.
        self.assertEqual(data.old.donors(keys), [4,0,1,2,3])
        result = data.donor_indices(keys,ids)
        self.assertEqual(result,[2,3,4,0,1])
        self.assertTrue(all(ids[i] != ids[j] for i,j in enumerate(result)))


class ImageChecks(unittest.TestCase):
    @staticmethod
    def blob(color, width=20, level=6):
        data = io.BytesIO()
        Image.new("RGB", (width,16), (color,1,2)).save(data,format="PNG",compress_level=level)
        return data.getvalue()

    def test_hashes_and_shapes(self):
        root = Path("/synthetic")
        files = ["s/"+str(i)+".png" for i in range(4)]
        key = (files, None, None, None)
        storage = {root/f:self.blob(i) for i,f in enumerate(files)}
        with patch.object(Path, "read_bytes", new=lambda p:storage[p]):
            result = data.read_images(root,[key])
            self.assertEqual(result[files[0]]["size"], [20,16])
            ref = result[files[0]]
            for field in ("rgb", "sha"):
                excluded = dict(path="prior.png",sha="old",rgb="old")
                excluded[field] = ref[field]
                with self.assertRaisesRegex(ValueError, "Repeated image"):
                    data.read_images(root,[key],[excluded])
            storage[root/files[3]] = self.blob(0,level=0)
            self.assertNotEqual(storage[root/files[0]],storage[root/files[3]])
            with self.assertRaisesRegex(ValueError,"Repeated image"):
                data.read_images(root,[key])
            storage[root/files[3]] = self.blob(3,width=24)
            with self.assertRaisesRegex(ValueError,"Different image sizes"):
                data.read_images(root,[key])

    def test_invalid_paths(self):
        for path in ("../sample.png","/untrusted/file.png"):
            with self.assertRaisesRegex(ValueError,"Unsafe image"):
                data.read_images(Path("/synthetic"), [([path],None,None,None)])

    def test_bound_training_digest(self):
        with patch.object(Path,"read_bytes",return_value=json.dumps({"fake":1}).encode()):
            with self.assertRaisesRegex(ValueError,"Training source"):
                data.inventory(Path("invalid.jsonl"))


if __name__ == "__main__":
    unittest.main()
