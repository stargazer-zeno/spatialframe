"""Exercise S3e final-pixel controls and scoring using unittest discovery.

Construct lossless two-region images and fabricated answer vectors. No model,
dataset or upstream geometry state is needed to verify readout invariants.
"""
from hashlib import sha256
import json
import unittest

import numpy as np
from PIL import Image,ImageDraw

from mirrorframe.canvas_pixels_v4 import (BLUE,RED,BLACK,YELLOW,VARIANTS,
        captions,exchange,read,variants)
from v4_s3e_readout import photo_captions
from v4_s3e_score import native_index,checked_score,choice,relation_scores


def toy(red,blue=None):
    im=Image.new('RGB',(512,512),BLACK)
    d=ImageDraw.Draw(im)
    d.rectangle([0,0,255,511],fill=YELLOW)
    for x,col in ((red,RED),(blue,BLUE)):
        if x is not None:
            d.ellipse((x-9,201,x+9,219),fill=col)
    return im


class Pixels(unittest.TestCase):
    def test_single(self):
        for x,expected in ((105,0),(390,1)):
            im=toy(x)
            self.assertEqual([read(v)['answer'] for v in variants(im)],
                             [expected,expected,1-expected,1-expected])
            self.assertEqual(exchange(exchange(im)).tobytes(),im.tobytes())

    def test_double(self):
        im=toy(340,60)
        a,b,c,d=variants(im)
        self.assertEqual([read(v)['answer'] for v in (a,b,c,d)],[1,1,0,0])
        self.assertEqual(sorted(a.getcolors()),sorted(c.getcolors()))
        self.assertEqual(c.getpixel((4,8)),YELLOW)
        self.assertEqual(exchange(c).tobytes(),im.tobytes())

    def test_two_same_side_are_ambiguous(self):
        self.assertIsNone(read(toy(70,195))['answer'])

    def test_wrong_palette(self):
        im=toy(16)
        im.putpixel((7,0),(8,4,1))
        with self.assertRaises(ValueError):
            read(im)
        with self.assertRaises(ValueError):
            read(toy(50).resize((224,224)))

    def test_rotation_without_color_exchange(self):
        x=toy(470,161)
        self.assertEqual(read(x)['answer'],read(x.transpose(Image.Transpose.ROTATE_90))['answer'])

    def test_labels_not_location(self):
        self.assertEqual(captions(True),captions(read(toy(99,375))['two']))
        self.assertNotEqual(captions(False),captions(True))
        p=photo_captions('Which object is the van facing towards, the zebra or the car?')
        self.assertIn('zebra',p[0])
        self.assertIn('car',p[1])


class Scoring(unittest.TestCase):
    def test_permuted_vocabulary(self):
        self.assertEqual(native_index(0,['a','z'],['z','a']),1)
        self.assertEqual(native_index(None,['a','z'],['z','a']),-1)
        with self.assertRaises(ValueError):
            native_index(0,['a','z'],['z','b'])

    def test_logits(self):
        self.assertEqual(choice([0.,1.]),1)
        self.assertEqual(choice([-2.,-2.]),-1)
        for x in ([1],[1,2,3],[1,np.nan],[np.inf,1]):
            with self.assertRaises(ValueError):
                choice(x)

    def test_record_binding(self):
        pair=captions(True)
        item=dict(uid='i',mode='rotate',source='x')
        r=dict(item,text=sha256(json.dumps(pair).encode()).hexdigest(),scores=[-1.,-2.])
        self.assertEqual(checked_score(r.copy(),item,pair),0)
        for alt in (dict(item,source='y'),dict(item,mode='original')):
            with self.assertRaises(ValueError):
                checked_score(r.copy(),alt,pair)
        with self.assertRaises(ValueError):
            checked_score(r.copy(),item,pair[::-1])

    def test_wrong_but_consistently_swapped(self):
        ids=['a','b','c']
        def pack(rows):
            return {v:dict(zip(ids,arr)) for v,arr in zip(VARIANTS,zip(*rows))}
        m=dict(pixel=pack([[0,0,1,1],[1,1,0,0],[0,0,1,1]]),
               clip=pack([[1,1,0,0],[1,1,1,1],[None,None,None,None]]))
        a=relation_scores(ids,m,dict(a=0,b=1,c=0),{i:dict(group=i) for i in ids})
        self.assertEqual(a['scores']['clip']['all_four'],0)
        self.assertEqual(a['scores']['clip']['swap_changed'],1)
        self.assertEqual(a['scores']['clip']['invalid'],4)
        self.assertEqual(a['delta']['paired']['wins'],3)


class ModelAudit(unittest.TestCase):
    def test_ordered_contrast(self):
        from v4_s3e_balance import contrast
        a=contrast([1.,4.,3.,2.])
        self.assertEqual(a,dict(one=0,two=1,rotated_two=0,four=-1))
        self.assertEqual(contrast([2.,0.,2.,0.])['two'],-1)

    def test_unordered_object_map(self):
        from v4_s3e_gpu_score import decode
        r=dict(colors={'pear':'blue','apple':'red','ref':'yellow'},category='facing')
        self.assertEqual(decode(toy(330,130),r),('pear','ok'))
        self.assertEqual(decode(toy(120,350),r),('apple','ok'))
        self.assertEqual(decode(toy(20),r),(None,'wrong_arity_or_task'))

    def test_raster_hash(self):
        from v4_s3e_record import image_record
        from v4_s3e_readout import unpack
        im=toy(71)
        mark=sha256(im.tobytes()).hexdigest()
        r=dict(colors={'ref':'yellow','dog':'red'},answer='Left',
               calls=[dict(images=[dict(size=[512,512],rgb=mark)])])
        rec,b=image_record(im,r)
        self.assertEqual(rec,dict(rgb=mark,consumed=True))
        self.assertEqual(unpack(b).tobytes(),im.tobytes())
        with self.assertRaises(ValueError):
            image_record(toy(77),r)
        with self.assertRaises(ValueError):
            image_record(None,r)
        self.assertFalse(image_record(toy(77),dict(r,answer='fail'))[0]['consumed'])

    def test_visual_trace_replacement(self):
        from v4_s3e_gpu_score import check_record
        r=dict(uid='i',condition='boxes',input_sha256='abc',reply='left',seconds=.1)
        check_record(r,('i','boxes','abc'))
        for change in (dict(seconds=-1),dict(input_sha256='def'),dict(condition='raw')):
            with self.assertRaises(ValueError):
                check_record(dict(r,**change),('i','boxes','abc'))

    def test_observer_lifecycle(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from v4_s3e_record import base,run
        from v4_s3_population import write
        from v4_s3_assets import sha
        im=toy(90)
        mark=sha256(im.tobytes()).hexdigest()
        example=dict(colors={'ref':'yellow','cat':'red'},answer='Left',
                     calls=[dict(images=[dict(size=[512,512],rgb=mark)])])
        def predict(self,i,question):
            self.canvas=im if i==56 else None
            return example if i==56 else dict(answer=None,calls=[])
        def fake(root,folder,scope):
            folder.mkdir()
            t=object.__new__(base.Trace)
            with (folder/'traces.jsonl').open('x') as f:
                for i in range(1039):
                    print(json.dumps(dict(t.predict(i,'q'),uid=str(i))),file=f)
            write(folder/'seal.json',dict(n=1039,files={'traces.jsonl':sha(folder/'traces.jsonl')}))
        old=base.Trace
        with tempfile.TemporaryDirectory() as temp,patch.dict('os.environ',{}),patch.object(
                base.Trace,'predict',predict),patch.object(base,'run',fake):
            folder=Path(temp)/'out'
            run(None,None,folder)
            cells=json.loads((folder/'canvases/index.json').read_bytes())
            self.assertEqual(cells['56'],dict(rgb=mark,consumed=True))
            self.assertIsNone(cells['57'])
            self.assertIs(base.Trace,old)
            with self.assertRaises(FileExistsError):
                run(None,None,folder)
