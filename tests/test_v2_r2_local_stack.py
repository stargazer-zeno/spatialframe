"""Check R2 flip anatomy, anonymous crops and abstention with synthetic public inputs."""
import unittest
from PIL import Image
from mirrorframe.animal_pose_local import FLIP, LIMBS
from mirrorframe.local_selector_v2 import choose, view


class LocalStackTest(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(tuple(FLIP[i] for i in FLIP),tuple(range(17)))
        for end in ('front','hind'):
            self.assertEqual(tuple(FLIP[i] for i in LIMBS['left_'+end]), LIMBS['right_'+end])

    def test_crop(self):
        image = Image.new('RGB',(100,100))
        crop = view(image,[20,20,60,60],[40,40,50,50])
        self.assertEqual(crop.size,(60,60))
        self.assertEqual(crop.getpixel((10,10)),(39,128,227))
        self.assertEqual(crop.getpixel((30,30)),(255,153,0))
        self.assertEqual(image.getbbox(),None)

    def test_abstention(self):
        self.assertIsNone(choose([],1,.5))
        self.assertIsNone(choose([.9],1,.5))
        self.assertIsNone(choose([3,3.1],1,.5))
        self.assertEqual(choose([2,3],1,.5),1)
        self.assertIsNone(choose([float('nan')],1,.5))

    def test_incomplete_run_cannot_grade(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from v2_r2_evaluate import grade
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError) as caught:
            grade(Path(tmp))
        self.assertEqual(Path(caught.exception.filename).name,'seal.json')

    def test_binary_ids_from_local_tokenizer(self):
        from transformers import AutoTokenizer
        from pathlib import Path
        path = Path('/root/nas/model/Qwen3.5-9B')
        if path.is_dir():
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            yes, no = (tok.encode(x,add_special_tokens=False) for x in ('Yes','No'))
            self.assertEqual((len(yes),len(no)),(1,1))
            self.assertNotEqual(yes,no)
