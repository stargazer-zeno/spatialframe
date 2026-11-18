"""Test conservative withdrawal and invalid-pair removal in final review."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('final_review',Path(__file__).resolve().parents[1]/'scripts/annotation/finalize_full_human_tool_review.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class FinalReviewTests(unittest.TestCase):
    def test_invalid_pair_removed_and_wrong_tool_falls_back(self):
        inputs=[dict(pair_id='bad',question_id='bad_body',image='bad.jpg'),dict(pair_id='ok',question_id='ok_body',image='ok.jpg')]
        supervision=[dict(question_id=x['question_id']) for x in inputs]
        observations=[dict(question_id=x['question_id'],observation=dict(status='ok'),repair_pending=False) for x in inputs]
        reviews=[dict(id='bad',annotation_status='provisional',question_ids=['bad_body'],accepted=False,evidence_verified=False),dict(id='ok',annotation_status='provisional',question_ids=['ok_body'],accepted=False,evidence_verified=False)]
        withdrawn={'ok_body':dict(result_sha256='hash',note='wrong target')}
        got=m.apply_decisions(inputs,supervision,observations,reviews,{'bad'},withdrawn)
        self.assertEqual([r['question_id'] for r in got[0]],['ok_body'])
        self.assertEqual(got[2][0]['observation']['status'],'unavailable')
        self.assertEqual(got[2][0]['observation']['image'],'ok.jpg')
        self.assertEqual(got[3][0]['annotation_status'],'unresolved')

    def test_cannot_withdraw_removed_or_unknown_question(self):
        inputs=[dict(pair_id='bad',question_id='bad_body',image='bad.jpg')]
        supervision=[dict(question_id='bad_body')];observations=[dict(question_id='bad_body')]
        reviews=[dict(id='bad',annotation_status='provisional')]
        with self.assertRaises(AssertionError):m.apply_decisions(inputs,supervision,observations,reviews,{'bad'},{'bad_body':{}})
        with self.assertRaises(AssertionError):m.apply_decisions(inputs,supervision,observations,reviews,set(),{'missing':{}})


if __name__=='__main__':unittest.main()
