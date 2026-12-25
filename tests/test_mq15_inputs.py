"""Synthetic input invariance and intervention tests for MQ15. Use unittest discover."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq15_inputs as m
import mq15_infer as runner


A = "person with initial bounding box coordinates [5,5,30,50]"
B = "person with initial bounding box coordinates [10,25,160,320]"
OPTIONS = ["(1) Front|Left|Above. (2) Below.", "(1) Behind|Right.", "(1) Above.", "(1) Left."]


def row(offset=0):
    question = ("Between 0.0s and 31.0s, from the perspective of camera at 6.0s, "
                f"how does the direction of {A} to {B} change?")
    return dict(question=question, options=OPTIONS, donor=int(offset == 0),
                frames=[dict(path=str(i+offset),sha="hash",time=i+offset) for i in range(32)],
                indices=list(range(0,30,2))+[31])


class InputContract(unittest.TestCase):
    def test_same_description_different_boxes(self):
        q = row()["question"]
        inv, opts = m.exchange(q, OPTIONS)
        self.assertEqual(inv, q.replace(f"{A} to {B}", f"{B} to {A}"))
        self.assertEqual(opts, ["(1) Behind|Right|Below. (2) Above.", "(1) Front|Left.",
                                "(1) Below.", "(1) Right."])
        self.assertEqual(m.exchange(inv, opts), (q, OPTIONS))
        with self.assertRaises(ValueError):
            m.exchange(q.replace("direction", "distance"), OPTIONS)
        with self.assertRaises(KeyError):
            m.exchange(q, ["(1) Toward."])

    def test_text_and_box_controls(self):
        r = row()
        for control in ("text","text_no_box","options"):
            images, prompt = m.sample("video",None,[r],0,control)
            self.assertFalse(images)
            self.assertNotIn("Frames in order",prompt)
            self.assertEqual("Between" in prompt, control!="options")
            self.assertEqual("coordinates" in prompt, control=="text")
        self.assertEqual(m.prompt(r,"repeat"),m.prompt(r,"full"))
        self.assertIn("A. "+OPTIONS[1],m.prompt(r,"roll"))
        self.assertIn("D. "+OPTIONS[0],m.prompt(r,"roll"))
        (pic,), prompt = m.sample("video",None,[r],0,"bbox")
        self.assertEqual(pic.getpixel((5,5)),(255,255,0))
        self.assertEqual(pic.getpixel((10,25)),(0,255,255))
        self.assertEqual(pic.getpixel((0,0)),(128,128,128))

    @patch.object(m,"load",side_effect=lambda root,name,sha:int(name))
    def test_keep_reference_and_borrow_pixels_only(self,_):
        jobs = [row(),row(100)]
        def run(mode):
            return m.sample("video",None,jobs,0,mode)
        base, prompt = run("full")
        self.assertEqual(base,jobs[0]["indices"])
        self.assertEqual(run("first")[0],[0])
        self.assertEqual(run("dense")[0], list(range(32)))
        self.assertEqual(run("wrong"),([100+j for j in base],prompt))
        self.assertEqual(run("swap")[0],base)
        shuffled, shuffled_prompt = run("shuffle")
        self.assertEqual(prompt, shuffled_prompt)
        self.assertEqual(shuffled[:4],[0,31,28,6])
        self.assertEqual(shuffled[-2:],[4,2])
        self.assertCountEqual(base,shuffled)

    def test_gray_and_nonquery_swap(self):
        from PIL import Image
        r = dict(row(),query=1,question="If I turn left, will I get closer to the tree?")
        r["frames"] = r["frames"][:3]
        with patch.object(m,"load",side_effect=lambda root,name,sha:Image.new("RGB",(1,1),(int(name),0,0))):
            def pixels(mode):
                return [p.getpixel((0,0))[0] for p in m.sample("around",None,[r],0,mode)[0]]
            self.assertEqual(pixels("query"),[128,1,128])
            self.assertEqual(pixels("first"),[0,128,128])
            self.assertEqual(pixels("shuffle"),[2,1,0])
            self.assertNotIn("tree",m.prompt(r,"template"))

    def test_frame_hash_and_path(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"pic").write_bytes(b"changed")
            for path in ("../pic","/pic"):
                with self.assertRaises(AssertionError):
                    m.load(d,path,"irrelevant")
            with self.assertRaisesRegex(ValueError,"Changed frame"):
                m.load(d,"pic","wrong")

    def test_inference_contract_no_labels(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            def seal(r):
                b = ((json.dumps(r)+"\n")*64).encode()
                (d/"public.jsonl").write_bytes(b)
                code = sha256(Path(runner.__file__).with_name("mq15_video.py").read_bytes()).hexdigest()
                s = dict(files={"public.jsonl":sha256(b).hexdigest()},split="dev",seed=20261226,n=64,code=code)
                (d/"public.seal.json").write_text(json.dumps(s))
            seal(row())
            self.assertEqual(len(runner.inputs("video",d)[0]),64)
            seal(dict(row(),gold=1))
            with self.assertRaises(AssertionError):
                runner.inputs("video",d)
            (d/"public.jsonl").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"Seal mismatch"):
                runner.inputs("video",d)
