"""Check source metadata admission without network or external image downloads.

Run unittest discovery; missing license/attribution and unsafe URLs must fail.
"""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('source_acquisition',Path(__file__).parents[1]/'scripts/annotation/acquire_pipeline_1k_sources.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class SourceAcquisitionTests(unittest.TestCase):
    def sample(self):
        return dict(mime='image/jpeg',width=640,height=480,size=1000,url='https://upload.wikimedia.org/x.jpg',extmetadata=dict(LicenseShortName=dict(value='CC BY-SA 4.0'),LicenseUrl=dict(value='https://creativecommons.org/licenses/by-sa/4.0'),Artist=dict(value='Recorded author')))

    def test_requires_explicit_license_and_attribution(self):
        item=self.sample();self.assertTrue(module.eligible(item))
        for key in ['LicenseShortName','LicenseUrl','Artist']:
            item=self.sample();item['extmetadata'].pop(key);self.assertFalse(module.eligible(item))

    def test_disallows_unsupported_media_and_hosts(self):
        for key,value in [('mime','image/gif'),('width',100),('size',17_000_000),('url','https://upload.wikimedia.org.evil.example/x.jpg')]:
            item=self.sample();item[key]=value;self.assertFalse(module.eligible(item))
