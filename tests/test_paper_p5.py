"""Validate P5 licensing, duplicate components, blind requests and human release gates.

Run with unittest discovery. All test inputs and gateway responses are synthetic.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

from mirrorframe.io import sha256
from paper_p5_author import parse_receipt, render_question, request
from paper_p5_events import event_categories
from paper_p5_final_api import collect as collect_final, public_inputs, query_slot
from paper_p5_images import components, diversified
from paper_p5_packet import assignment, compare, validate_return
from paper_p5_release import choice_for, paired_choices
from paper_p5_sources import capture_date, inat_records, load, store
from paper_p5_transport import record_missing


class P5Tests(unittest.TestCase):
    def test_date_is_capture_not_upload(self):
        self.assertIsNone(capture_date('2026-04-22'))
        self.assertIsNone(capture_date('2026-05-32'))
        self.assertIsNone(capture_date('range 2026-06-01 through 2026-07-03'))
        self.assertEqual(capture_date('<time>2026-05-02 06:34</time>'),'2026-05-02')

    def test_photo_itself_must_be_licensed(self):
        photo=dict(id=5,license_code='cc-by-nc',attribution='test',url='https://inaturalist-open-data.s3.amazonaws.com/photos/5/square.jpg',
                   original_dimensions={'height':500,'width':800})
        obs=dict(observed_on='2026-07-01',id=10,taxon={'name':'Test taxon'},user={'id':1},
                 license_code='cc0',photos=[photo],quality_grade='research')
        self.assertFalse(list(inat_records({'results':[obs]},'taxon','animal4')))
        photo['license_code']='cc-by'
        r,=inat_records({'results':[obs]},'taxon','animal4')
        self.assertEqual(r['original_id'],'5')
        self.assertEqual(r['group'],'inat:1|2026-07-01')

    def test_transitive_mirror_quarantine(self):
        def rec(key,value,mirror):
            return dict(key=key,fingerprint=[f'{value:016x}',f'{mirror:016x}'],sha256=key,received_sha256=key)
        prior={'historic':['0000000000000000','ffffffffffffffff']}
        # First is linked to old through its mirror; the second is linked only through the first.
        a=rec('a',0x7777777777777777,0xff)
        b=rec('b',0x7777777777777770,0xfff)
        c=rec('c',0xaaaaaaaaaaaaaaaa,0x5555555555555555)
        keep,edges=components([a,b,c],prior)
        self.assertEqual(keep,{'c'})
        self.assertTrue(any(e[0]=='a' and e[1]=='historical:historic' for e in edges))
        self.assertTrue(any(e[:2]==['b','a'] for e in edges))

    def test_stratification_independent_of_row_order(self):
        d=[{'key':str(i),'group':'ab'[i%2]} for i in range(5)]
        first=diversified(d,2)
        self.assertEqual(first,diversified(list(reversed(d)),2))
        self.assertEqual({r['group'] for r in first},{'a','b'})

    def test_event_hints_distinguish_named_event_from_year_category(self):
        self.assertEqual(event_categories(['Category:Tennis in 2026','Category:2026 Example Open',
                        'Category:Files from the 2026 Example Open','Category:Sport in Europe']),['2026 Example Open'])

    def test_only_current_public_frame_sent(self):
        draft=render_question('human2',dict(status='ok',body_question='Which hand holds the pen?',target='the hand holding the pen',owner='writer'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'opaque.jpg';image.write_bytes(b'test pixels')
            rec=dict(key='private_provider_id',family='human2',image=str(image),sha256=sha256(image),draft=draft,gold='SECRET_TEST')
            resp=Mock(status_code=200)
            resp.json.return_value=dict(choices=[dict(message=dict(content=json.dumps(dict(choice='left',target_xy=None,quality='uncertain',reason='test'))),finish_reason='stop')],
                                        usage={'total_tokens':8},model='mock',id='m')
            with patch('paper_p5_author.requests.post',return_value=resp) as mock:
                cfg={'VLM_API_KEY':'mock-only','VLM_CHAT_COMPLETIONS_URL':'https://example.invalid'}
                request(root,'body',rec,cfg);request(root,'body',rec,cfg)
                self.assertEqual(mock.call_count,1)
                m=json.dumps(mock.call_args.kwargs['json']['messages'])
                self.assertIn(draft['body_question'],m)
                self.assertNotIn('centerline',m)
                self.assertNotIn('private_provider_id',m)
                self.assertNotIn('SECRET_TEST',m)
                self.assertNotIn('mock-only',m)
                request(root,'screen',rec,cfg)
                m=json.dumps(mock.call_args.kwargs['json']['messages'])
                self.assertNotIn(draft['body_question'],m)
                self.assertIn('centerline',m)

    def test_author_can_abstain_and_guess_is_private(self):
        self.assertEqual(parse_receipt('author','{"status":"no_target","reason":"occluded"}','animal4')['status'],'no_target')
        draft=render_question('animal4',dict(status='ok',body_question='Which paw holds the stick?',target='the paw holding the stick',owner='dog',choice='Left front'))
        self.assertNotIn('choice',draft)
        with self.assertRaises(ValueError):
            parse_receipt('body','{"choice":"left","target_xy":null,"reason":"test","quality":"clear"}','animal4')

    def test_terminal_gateway_failure_links_real_attempts_once(self):
        from paper_p5_audit import charges
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'body'
            error = dict(binding={'image_sha256':'image','prompt_sha256':'prompt','phase':'body'}, attempts=[{'status':404}])
            for index in range(2):
                store(folder / f'item.failure-{index}.json', error)
            self.assertFalse(record_missing(folder))
            store(folder / 'item.failure-2.json', error)
            self.assertEqual(record_missing(folder), ['item'])
            self.assertFalse(record_missing(folder))
            summary = charges(sorted(folder.glob('*.json')))
            self.assertEqual(summary['attempts'], 3)
            self.assertEqual(summary['successful_responses'], 0)
            self.assertNotIn('review', load(folder / 'item.json'))

    def test_separate_blind_assignments_and_human_attestation(self):
        d=dict(body_question='Which hand holds the cup?',screen_question='Where is the cup-holding hand?',options=['Left','Right'])
        rows=[dict(key='private_source',family='human2',image='pixels/opaque.jpg',draft=d,quality='PRIVATE')]
        a,ma=assignment(rows,'A','s');b,mb=assignment(rows,'B','s')
        self.assertTrue(set(ma).isdisjoint(mb))
        self.assertNotIn('private_source',json.dumps(a))
        self.assertNotIn('PRIVATE',json.dumps(a))
        sub=dict(origin='independent_human',attested=True,reviewer='real-test-person',role='A',binding=a['binding'],
                 answers={q['id']:{'choice':'Left','note':''} for q in a['items']})
        self.assertEqual(validate_return(a,sub),'real-test-person')
        with self.assertRaises(ValueError):validate_return(b,sub)
        with self.assertRaises(ValueError):validate_return(a,dict(sub,origin='machine'))
        with self.assertRaises(ValueError):validate_return(a,dict(sub,answers={}))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pub=root/'review_packets';facts={}
            for p,m in [(a,ma),(b,mb)]:
                role=p['role'];assn=pub/f'assignment_{role}.json';mapping=pub/f'mapping_{role}.json'
                store(assn,p);store(mapping,m);facts[role]=dict(assignment_sha256=sha256(assn),mapping_sha256=sha256(mapping))
                store(root/f'{role}.json',dict(sub,role=role,binding=p['binding'],answers={k:{'choice':'Left','note':''} for k in m}))
            store(pub/'seal.json',{'roles':facts})
            with self.assertRaisesRegex(ValueError,'distinct'):compare(root,(root/'A.json',root/'B.json'),root/'output.json')
            self.assertFalse((root/'output.json').exists())

    def test_unresolved_disagreement_cannot_supply_gold(self):
        v={'A':{'choice':'Left'},'B':{'choice':'Right'}}
        with self.assertRaises(ValueError):choice_for('body',v,None,['Left','Right'])
        self.assertEqual(choice_for('body',v,dict(choice='exclude',reviewer='annotator',basis='target ambiguous'),['Left','Right']),'exclude')

    def test_excluding_screen_cannot_leave_an_unpaired_body(self):
        draft = {'options': ['Left', 'Right']}
        votes = {frame: {r: {'choice': 'Left'} for r in 'AB'} for frame in ('body', 'screen')}
        agreed, rejected = paired_choices('item', draft, votes, {})
        self.assertEqual(set(agreed), {'body', 'screen'})
        self.assertIsNone(rejected)
        decisions = {('item', 'screen'): {'reviewer': 'test', 'basis': 'centerline cuts the target', 'choice': 'exclude'}}
        self.assertEqual(paired_choices('item', draft, votes, decisions), ({}, 'screen'))

    def test_final_entrypoint_checks_release_before_loading_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            public = run / 'public'
            store(run / 'method_freeze.json', {'fixture': 'synthetic'})
            method = sha256(run / 'method_freeze.json')
            store(run / 'source_freeze.json', {'upstream_model_protocol': method})
            public.mkdir()
            files = {}
            for frame_index, frame in enumerate(('body', 'screen')):
                path = public / (frame + '_inputs.jsonl')
                with path.open('w') as stream:
                    for i in range(300):
                        image = run / (str(i) + '.jpg')
                        if frame_index == 0:
                            image.write_bytes(str(i).encode())
                        rec = dict(id=f'{300 * frame_index + i:024x}', image=str(image), image_sha256=sha256(image),
                                   question=frame + ' synthetic?', options=['A. Left', 'B. Right'])
                        stream.write(json.dumps(rec) + '\n')
                files[path.name] = sha256(path)
            seal = public / 'seal.json'
            store(seal, dict(approved_by_custodian_protocol=True, method_freeze=method, body=300, screen=300, inputs=files))
            valid_hash = sha256(seal)
            self.assertEqual(len(public_inputs(run, public, valid_hash)['screen']), 300)
            with patch('paper_p5_final_api.load_config') as creds:
                with self.assertRaisesRegex(ValueError, 'digest'):
                    collect_final(run, public, '0' * 64)
                (run / '2.jpg').write_bytes(b'different')
                with self.assertRaisesRegex(ValueError, 'image'):
                    collect_final(run, public, valid_hash)
                creds.assert_not_called()

    def test_final_api_uses_one_frame_and_preserves_invalid_return(self):
        config = {'VLM_CHAT_COMPLETIONS_URL': 'https://example.invalid', 'VLM_API_KEY': 'mock'}
        method = dict(model='mock', temperature=0, max_tokens=256, prompt='Answer with the option letter only.')
        reply = Mock(status_code=200)
        reply.json.return_value = dict(choices=[dict(message={'content': 'unparseable!'}, finish_reason='length')],
                                       model='mock-ver', id='resp', usage={'total_tokens': 20})
        with patch('paper_p5_final_api.requests.post', return_value=reply) as post:
            actual = query_slot(config, method, 'data:image/png;base64,xxxx', 'Only this question?', ['A. Left', 'B. Right'])
        receipt, = actual['attempts']
        self.assertEqual((receipt['text'], receipt['finish'], receipt['usage']['total_tokens']), ('unparseable!', 'length', 20))
        message, = post.call_args.kwargs['json']['messages']
        image, text = message['content']
        self.assertEqual(text['text'], 'Only this question?\nA. Left\nB. Right\n' + method['prompt'])
        self.assertEqual(image['image_url']['url'], 'data:image/png;base64,xxxx')
        self.assertEqual(post.call_count, 1)
