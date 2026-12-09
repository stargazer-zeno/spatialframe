"""Check model identity, abstention and missing-response handling in P5 single-model export."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_p5_gemini_only import MODEL, choice


class GeminiChoiceTest(unittest.TestCase):
    def test_release_requires_a_bound_gemini_response(self):
        row=dict(id='q',image_sha256='s',options=['Left','Right'])
        receipt=dict(model=MODEL,id='q',image_sha256='s',attempts=[dict(status=200,model=MODEL,text='B. Right')])
        self.assertEqual(choice(receipt,row),'B')
        for value,expected in [('?', '?'),('A. Right',None),('A\nB',None)]:
            receipt['attempts'][0]['text']=value
            self.assertEqual(choice(receipt,row),expected)
        receipt['attempts']=[dict(status=502)]
        self.assertIsNone(choice(receipt,row))
        with self.assertRaises(AssertionError):
            choice(dict(receipt,model='different'),row)
