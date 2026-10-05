"""Exercise source-safe expansion selection without models or real data mutation.

Usage: unittest discovery. Synthetic manifests test excluded pilot/near-duplicate
sources, split/stratum quotas and deterministic reserves; pixels test flip hashes.
"""
import unittest
from PIL import Image, ImageOps
from mirrorframe.expansion import select_candidates, dhash


class ExpansionTests(unittest.TestCase):
    def fixtures(self):
        return [dict(sample_id=f'{split}_{part}_{i}',source_group=f'{split}_{part}_{i}',
                     image=f'human_{part}_limb{i}.jpg',split=split)
                for split in ['train','val','test'] for part in ['upper','lower'] for i in range(205)]

    def test_exclusions_quotas_and_reserve_are_deterministic(self):
        rows=self.fixtures();old={'train_upper_0','val_lower_0'};near={'train_upper_1','val_lower_1'}
        rows.append(dict(rows[0],sample_id='same_old_source',image='human_upper_limb_duplicate.jpg'))
        selected,reserve=select_candidates(rows,old,near)
        self.assertEqual(len(selected),440)
        self.assertEqual(sum(r['pilot_split']=='train' for r in selected),360)
        self.assertEqual(sum(r['pilot_split']=='dev' for r in selected),80)
        ids={r['sample_id'] for r in selected+reserve}
        self.assertFalse(ids&(old|near|{'same_old_source'}))
        self.assertTrue(all(r['split']!='test' for r in selected+reserve))
        self.assertFalse({r['sample_id'] for r in selected}&{r['sample_id'] for r in reserve})
        self.assertEqual((selected,reserve),select_candidates(list(reversed(rows)),old,near))

    def test_source_group_not_counted_as_multiple_samples(self):
        rows=self.fixtures();base=rows[3]
        rows.extend(dict(base,sample_id=f'extra{i}') for i in range(20))
        selected,reserve=select_candidates(rows,set(),set())
        all_rows=selected+reserve
        self.assertEqual(len({r['source_group'] for r in all_rows}),len(all_rows))

    def test_insufficient_safe_pool_rejected(self):
        with self.assertRaisesRegex(ValueError,'insufficient safe pool'):
            select_candidates(self.fixtures(),set(),{f'train_upper_{i}' for i in range(30)})

    def test_flip_fingerprint_is_pixel_based(self):
        im=Image.new('L',(9,8));im.putdata([255-x*20 for y in range(8) for x in range(9)])
        self.assertNotEqual(dhash(im),dhash(ImageOps.mirror(im)))
        self.assertEqual(dhash(im),dhash(ImageOps.mirror(ImageOps.mirror(im))))


if __name__=='__main__':unittest.main()
