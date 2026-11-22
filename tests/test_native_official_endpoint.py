"""Check fallback isolation and ensure official grading rejects incomplete predictions before reading gold."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import native_official_endpoint as endpoint


class OfficialEndpointTests(unittest.TestCase):
    def test_unrequested_and_unavailable_keep_original_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            row=dict(id='one',requested=False,image='original.png')
            view,tool=endpoint.selected_view(root,row)
            self.assertFalse(view['used'])
            self.assertEqual(view['image'],row['image'])
            self.assertEqual(tool,{})
            (root/'results').mkdir()
            (root/'results/one.json').write_text(json.dumps({'observation':{'status':'unavailable','image':'rejected.png'}}))
            view,tool=endpoint.selected_view(root,dict(row,requested=True))
            self.assertFalse(view['used'])
            self.assertEqual(view['image'],'original.png')
            self.assertEqual(tool,{})

    def test_missing_rotation_blocks_grading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for file in ('raw','Init','routes'):
                (root/(file+'.jsonl')).write_text('')
            with patch.object(endpoint,'sha256',side_effect=RuntimeError('attempt to open gold')):
                with self.assertRaises(AssertionError):
                    endpoint.grade(root)
