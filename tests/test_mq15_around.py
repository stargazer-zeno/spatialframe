"""Synthetic checks for MQ15 Around preparation. Run unittest discover -s tests -p test_mq15_around.py."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq15_around as a
from mq8_data import checked


def cell(head, query, turn, rid):
    text = (f"Based on these three images (image 1, 2, and 3) showing the same scene "
            f"from different viewpoints ({head}, left, and right): If I am standing at "
            f"the same spot and facing the same direction as shown in image {query}, "
            f"then I turn {turn} and go straight, what is my position?")
    options = (["Far.", "Near.", "Behind.", "Left."] if turn == "left"
               else ["Behind.", "Far.", "Left.", "Near."])
    return rid, text, options


def fixture():
    folders, images = {}, {}
    for i in range(27):
        directory = f"folder{i}"
        folders[directory] = {}
        for h, head in enumerate(a.VIEWS):
            paths = [f"{directory}/{p}.png" for p in (h, 2, 3)]
            for p in paths:
                signature = sha256(p.encode()).hexdigest()
                images[p] = dict(folder=directory, path=p, sha=signature, rgb=signature, size=(9, 8))
            table = {(q, t): cell(head, q+1, t, f"id_{i}_{head}_{q}_{t}")
                     for q in (1, 2) for t in a.TURNS}
            folders[directory][head] = paths, table
    return folders, images


class Around(unittest.TestCase):
    def test_parser_preserves_native_punctuation(self):
        rid, stem, choices = cell("front", 3, "right", "r")
        text = stem+" "+" ".join(f"{k}. {v}" for k,v in zip("ABCD", choices))
        h, slot, values = a.parse(rid, text)
        self.assertEqual((h,slot), ("front",(2,"right")))
        self.assertEqual(values, (rid, stem, tuple(choices)))
        for bad in (text.replace("image 3,", "image 1,"), text.replace("Near.", "Far.")):
            with self.assertRaises(ValueError):
                a.parse(rid, bad)

    def test_folder_isolation(self):
        folders, images = fixture()
        dev, d, _ = a.build(folders, images, "dev")
        hold, h, _ = a.build(folders, images, "hold")
        self.assertEqual((len(dev),len(hold)),(144,72))
        self.assertEqual({v["pair"] for v in d},set(range(72)))
        self.assertEqual({v["pair"] for v in h},set(range(72,108)))
        self.assertFalse({v["source"] for v in d} & {v["source"] for v in h})
        self.assertFalse({p["path"] for x in dev for p in x["frames"]}
                         & {p["path"] for x in hold for p in x["frames"]})
        self.assertEqual(dev, a.build(dict(reversed(list(folders.items()))), images, "dev")[0])

    def test_pairs_and_borrowed_triplets(self):
        folders, images = fixture()
        public, rows, _ = a.build(folders, images, "dev")
        for k, (x,r) in enumerate(zip(public,rows)):
            self.assertEqual(set(x), {"question","options","frames","query","donor"})
            self.assertTrue(all(set(p)=={"path","sha"} for p in x["frames"]))
            self.assertEqual(r["turn"], a.TURNS[k%2])
            self.assertEqual(x["query"], 1+(k%4)//2)
            self.assertEqual(x["frames"], public[k^1]["frames"])
            self.assertEqual(set(x["options"]), set(public[k^1]["options"]))
            self.assertNotEqual(x["options"], public[k^1]["options"])
            d = x["donor"]
            self.assertNotEqual(rows[d]["source"],r["source"])
            self.assertEqual(d, public[4*(k//4)]["donor"])
            self.assertEqual((k//4)%2,(d//4)%2)
            self.assertEqual(len(set(p["path"] for p in x["frames"])),3)

    def test_no_singleton_donor(self):
        folders, images = fixture()
        images["folder0/0.png"]["size"] = (100,100)
        with self.assertRaisesRegex(ValueError,"donor"):
            a.donors(list(folders),folders,images)

    def test_duplicate_pixels_and_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            groups = {}
            for n in ("a","b"):
                (root/n).mkdir()
                paths = [f"{n}/{i}.png" for i in range(3)]
                groups[n] = {"front": (paths, {})}
                for i,p in enumerate(paths):
                    Image.new("RGB",(32,32),(i,100,200)).save(root/p,compress_level=0 if n=="a" else 9)
            self.assertNotEqual((root/"a/0.png").read_bytes(),(root/"b/0.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "directories"):
                a.image_index(root,groups)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                a.image_index(root,{"a":{"front":(["../escape.png"],{})}})

    def test_separate_seals_and_answer_independence(self):
        folders, images = fixture()
        def generate(dest, gold):
            def lookup(src, selected):
                self.assertEqual(len(selected),144)
                return {k:gold for k in selected}
            with patch.object(a,"inventory",return_value=folders), \
                    patch.object(a,"image_index",return_value=images), \
                    patch.object(a,"answers",side_effect=lookup):
                a.prepare(dest.parent,dest,"dev")
            lab = checked(dest,"labels.jsonl","labels.seal.json")
            self.assertTrue(all(r["gold"]==gold for r in lab))
            seal = json.loads((dest/"labels.seal.json").read_bytes())
            self.assertEqual(set(seal["files"]),{"public.jsonl","public.seal.json","labels.jsonl","split.json"})
            for p,h in seal["files"].items():
                self.assertEqual(a.digest(dest/p),h)
        with tempfile.TemporaryDirectory() as directory:
            one, two = (Path(directory)/p for p in ("red","green"))
            generate(one,0)
            generate(two,3)
            self.assertEqual((one/"public.jsonl").read_bytes(), (two/"public.jsonl").read_bytes())
            self.assertNotEqual((one/"labels.jsonl").read_bytes(), (two/"labels.jsonl").read_bytes())
            with self.assertRaises(FileExistsError):
                a.prepare(one.parent,one,"dev")

    def test_source_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/"sample.jsonl"
            f.write_text("{}\n")
            with self.assertRaisesRegex(ValueError,"source"):
                a.inventory(f)


if __name__ == "__main__":
    unittest.main()
