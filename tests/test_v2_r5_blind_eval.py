"""Exercise the R5 blind boundary, frozen policy replay and paired recount.

Run with unittest and PYTHONPATH=src:scripts. All question and scoring fixtures
are synthetic and temporary. Only frozen training weights are used in replay.
"""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from v2_r4_train_and_eval import features
from v2_r5_collect_and_forward import (ANCHORS,POINTS,blind_paths,frozen_policy,public_rows,seal,write)
from v2_r5_evaluate import evaluate,statistics
from v2_r5_recount import recount_section


class BlindConsensusTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_body_screen_same_image_and_deadzone(self):
        from v2_r3_build_data import local_view
        from v2_r4_train_and_eval import candidate_votes
        from v2_r5_collect_and_forward import frame_aligned_observation

        opts = ['left', 'right']
        for question, x, expected in [
            ('Which hand is raised?', 100, 'right'),
            ('Which side of the image contains the hand?', 100, 'left'),
            ('Which side of the image contains the hand?', 420, 'left'),
            ('Which side of the image contains the hand?', 440, None),
            ('Which side of the image contains the hand?', 460, 'right'),
        ]:
            with self.subTest(question=question, x=x):
                row = dict(id='q', question=question, image_sha256='same', options=opts)
                c = dict(anatomy='right_hand', box=[x, 100, x+120, 300])
                obs = dict(id='q', image_sha256='same', public_question=question,
                           scores=[5], candidates=[c])
                aligned = frame_aligned_observation(row, obs, (1000, 1000))
                view, _ = local_view(row, aligned, dict(accept=3, gap=0), (1000, 1000))
                self.assertEqual(view['proposed'], expected or 'none')
                best = candidate_votes(aligned, opts)[2]
                self.assertEqual(None if best is None else opts[best], expected)
                self.assertEqual(c['anatomy'], 'right_hand')

    def test_public_whitelist(self):
        draft = dict(key='image',sha256='sha',family='human2',group='g',image='pixel.jpg',
                     draft=dict(body_question='Which hand?',screen_question='Which side of the image?',
                                options=['Left','Right'],target='hand',owner='person'))
        rows = public_rows([draft],{}, {},self.folder)
        self.assertEqual(len(rows),2)
        for field in ('answer','gold','consensus_votes'):
            secret = copy.deepcopy(draft)
            secret['draft'][field] = 'private'
            with self.assertRaises(ValueError):
                public_rows([secret],{}, {},self.folder)
        with self.assertRaises(ValueError):
            public_rows([draft],{'sha'}, {},self.folder)

    def test_grade_never_opens_labels_with_incomplete_seal(self):
        run = self.folder
        write(run/'forward/manifest.json',{})
        with self.assertRaises(ValueError):
            seal(run)
        with patch('v2_r5_evaluate.datasets') as refs:
            with self.assertRaises(FileNotFoundError):
                evaluate(run)
            write(run/'blind/seal.json',dict(upstream=ANCHORS,files={k:'bad' for k in blind_paths()}))
            with self.assertRaises((KeyError,ValueError)):
                evaluate(run)
            refs.assert_not_called()

    def test_frozen_guard_on_permuted_p5_axes(self):
        for opts,slot in [(['left','right'],0),(['right','left'],1)]:
            raw = [[4,0],[0,4]][slot:]+[[4,0],[0,4]][:slot]
            item = dict(id='opaque',source_group='g',image_sha256='img',question='Which hand is raised?',options=opts)
            obs = dict(id='opaque',image_sha256='img',scores=[5],candidates=[dict(anatomy='left')])
            dual = dict(id='opaque',options=opts,group='g',applied={'local/clean':True},scores={'local/clean':raw})
            row = (item,dict(id='opaque',values=[dict(direct=z) for z in raw]),dual,
                   dict(id='opaque',vote=slot,logits=raw),obs,dict(id='opaque',frame='egocentric_body'),dict(id='opaque'),None)
            record = features(row,'local','clean')
            self.assertTrue(record['guard'])
            predictions, = frozen_policy('local','20261125',[record])
            self.assertEqual(set(predictions),set(POINTS))
            self.assertTrue(all(p==[slot,slot] for p,_ in predictions.values()))

    def test_pair_and_scalar_recount(self):
        units = [('g1',[('b',0),('s',1)]),('g2',[('d',0),('t',1)])]
        names = ['Base','SFT-Cyclic']
        bank = {k:dict(predictions={'Base':p,'SFT-Cyclic':[0,0]},calls=dict.fromkeys(names,False))
                for k,p in [('b',[0,0]),('s',[1,0]),('d',[0,0]),('t',[1,1])]}
        banks = [bank]*3
        out = statistics(units,banks,names)
        self.assertEqual(out['Vanilla']['arms']['Base']['hits'],[2]*3)
        self.assertEqual(out['Circular']['arms']['Base']['hits'],[1]*3)
        recount_section(units,banks,names,out)
        out['Circular']['paired']['Base minus SFT-Cyclic']['fixed'][0] += 1
        with self.assertRaises(ValueError):
            recount_section(units,banks,names,out)
