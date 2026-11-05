"""Check exact JSON envelope compatibility without coordinate or prompt repair.

Run unittest discovery. Malformed wrappers and geometry stay unavailable; the
original v1 remains strict, while v2 histories match every old experiment arm.
"""
import json
import unittest
from mirrorframe.relational_grounding import parse_boxes as v1
from mirrorframe.relational_grounding_v2 import parse_boxes as v2
from mirrorframe.relational_tool_probe import history as old_history, CONDITIONS
from mirrorframe.relational_tool_probe_v2 import history as new_history


class GroundingEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.value=dict(subject_box=[92,276,513,997],target_box=[440,450,513,505])
        self.text=json.dumps(self.value)

    def test_exact_envelope_changes_no_geometry_and_preserves_v1(self):
        for wrapper in ('```json\n'+self.text+'\n```\n','```\n'+self.text+'\n```'):
            self.assertEqual(v1(wrapper)['status'],'unavailable')
            self.assertEqual(v2(wrapper),v1(self.text))
            self.assertEqual(v2(wrapper)['boxes'],self.value)
        self.assertEqual(v2(self.text),v1(self.text))

    def test_extra_text_and_multiple_blocks_not_silently_discarded(self):
        wrapped='```json\n'+self.text+'\n```'
        for text in (wrapped+'\n'+wrapped,'prediction: '+wrapped,wrapped+'\nanswer:left',wrapped[:-3],
                     '```python\n'+self.text+'\n```','```json '+self.text+'```'):
            self.assertEqual(v2(text)['status'],'unavailable',text)

    def test_invalid_geometry_and_duplicate_fields_still_rejected(self):
        texts=['{"subject_box":null,"target_box":null,"target_box":null}',
               json.dumps(dict(self.value,target_box=[900,900,950,950])),
               json.dumps(dict(self.value,answer='left')),
               json.dumps(dict(self.value,target_box=[1,2,1,3]))]
        for text in texts:self.assertEqual(v2('```json\n'+text+'\n```')['status'],'unavailable')
        self.assertEqual(v2('```json\n{"subject_box":null,"target_box":null}\n```')['reason'],'model_abstained')

    def test_all_model_answer_histories_unchanged(self):
        item=dict(image='/image.png',question='红帽男子的抬起准备迈步的脚属于其自身的左侧还是右侧？')
        for arm in CONDITIONS:
            for status in ('ok','unavailable'):
                view='/view.png' if arm not in ('OLD_D','D') and status=='ok' else None
                self.assertEqual(old_history(item,arm,view,status),new_history(item,arm,view,status))
