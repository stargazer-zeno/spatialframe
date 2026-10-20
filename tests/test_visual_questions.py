"""Synthetic formal-question identity and isolation checks, run by unittest."""
import unittest
from mirrorframe.visual_questions import runtime_input, question_key, execution_key, validate


class FormalQuestionTests(unittest.TestCase):
    def row(self, frame='body'):
        question = ('男孩的握着勺子的手属于其自身的左侧还是右侧？' if frame == 'body' else
                    '男孩的握着勺子的手中心位于该人物双肩中点的画面左侧还是画面右侧？')
        r = dict(question_id='p_'+frame, pair_id='p', source_group='s', image='i.png',
                 image_sha256='pixels', question=question, frame=frame, split='new_train',
                 part='upper', accepted=False)
        r['question_version'] = question_key(r)
        return r

    def test_runtime_whitelist_excludes_added_gold(self):
        r = dict(self.row(), semantic_answer='left', body_identity='left',
                 owner_box=[1,2,3,4], paired_answer='right')
        self.assertEqual(set(runtime_input(r)), {'image','question'})
        self.assertEqual(runtime_input(r)['question'], r['question'])

    def test_shared_execution_requires_full_query_and_backend_identity(self):
        body, screen = self.row(), self.row('screen')
        self.assertNotEqual(question_key(body), question_key(screen))
        self.assertEqual(execution_key(body,{}), execution_key(screen,{}))
        self.assertNotEqual(execution_key(body,{}), execution_key(body,{'threshold':0.9}))
        revised = dict(body, question=body['question'].replace('握着','没有握着'))
        self.assertNotEqual(execution_key(body,{}), execution_key(revised,{}))
        self.assertNotEqual(question_key(body), question_key(revised))
        self.assertEqual(execution_key(body,{}), execution_key(dict(body, accepted=True),{}))

    def test_pairs_and_metadata_fail_closed(self):
        validate([self.row(), self.row('screen')])
        for rows in ([self.row()], [self.row(),dict(self.row('screen'),split='new_eval')],
                     [dict(self.row(),semantic_answer='left'),self.row('screen')]):
            with self.assertRaises(ValueError): validate(rows)


if __name__ == '__main__':
    unittest.main()
