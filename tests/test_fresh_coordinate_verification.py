"""Fresh verification declares actual image dimensions and avoids legacy lookup."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile
spec=importlib.util.spec_from_file_location('fresh',Path(__file__).resolve().parents[1]/'scripts/annotation/verify_full_coordinate_labels.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class FreshTests(unittest.TestCase):
    def test_dimension_template_not_normalized(self):
        s=m.pixel_prompt(m.core.LABEL_PROMPT,500,300)
        self.assertIn('"owner_box":[0,0,500,300]',s);self.assertIn('image_size=[500,300]',s)
        self.assertNotIn('All coordinates normalized 0..1000.',s)
    def test_fresh_request_uses_only_run_cache(self):
        with tempfile.TemporaryDirectory() as t:
            api=m.FreshApi({},t);p=Path(t)/'items'/'q';p.mkdir(parents=True);(p/'pixel_label.json').write_text('{}')
            with patch.object(m.repair,'transport_image',return_value=('image.jpg',500,300)),patch.object(m.repair.TransportApi,'call',return_value={'status':'ok','value':{'status':'uncertain'}}) as call:
                r=api.call('q','label',{'image':'image.jpg'},m.core.LABEL_PROMPT)
            self.assertEqual(call.call_args.args[1],'pixel_label');self.assertFalse(r['legacy_label_reused'])
            self.assertEqual(r['value']['status'],'uncertain')

if __name__=='__main__':unittest.main()
