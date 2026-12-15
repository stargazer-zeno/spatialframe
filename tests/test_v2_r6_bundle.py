"""Exercise the R6 entry points using temporary synthetic blind receipts and metrics.

Run unittest with PYTHONPATH=src:scripts. Stage inventories, cohort metrics and historical comparisons use
synthetic values. All measured-trial fixtures and generated assets stay under /tmp.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import v2_r6_build_paper_bundle as paper
from v2_r5_collect_and_forward import SEEDS, blind_paths, forward_paths, methods, write, digest
from v2_r6_latency_probe import ARMS, sample, summarize
from v2_r6_verify_bundle import verify


class BundleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir='/tmp')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.reports = self.root/'reports'
        self.lat = self.root/'latency'
        self.out = self.root/'bundle'

    def test_missing_r5_and_latency(self):
        folder = self.reports/'v2_r5_blind_consensus'
        for missing in ('metrics.json','latency_metrics.json'):
            with self.assertRaisesRegex(FileNotFoundError,missing):
                paper.build(self.lat,self.out,self.reports)
            self.assertFalse(self.out.exists())
            if missing=='metrics.json':
                write(folder/missing,{})

    def test_sample_and_incomplete_measurements(self):
        rows = [dict(id=str(i), category='animal' if i%4 else 'human',
                     question='Which hand?' if i%2 else 'Which side of the image?',options=['Left','Right'])
                for i in range(200)]
        a = sample(rows)
        self.assertEqual(a,sample(rows[::-1]))
        self.assertEqual(len(set(a['ids'])),100)
        self.assertEqual(sorted(a['strata'].values()),[25,25,50])
        with self.assertRaisesRegex(ValueError,'incomplete latency'):
            summarize([],a['ids'],{})

    def test_live_skip_and_call_route_boundaries(self):
        import torch
        from v2_r6_latency_probe import Runtime
        row = dict(id='q', image=str(self.root/'pixel.png'), options=['A. Left','B. Right'],
                   question='Which hand?', image_sha256='synthetic', source_group='group')
        Image.new('RGB',(32,32)).save(row['image'])
        runtime = Runtime.__new__(Runtime)
        runtime.seed = SEEDS[0]
        runtime.reader = Mock()
        runtime.model = Mock()
        runtime.cut = dict(accept=3,gap=1)
        policy = Mock()
        policy.route.return_value = torch.tensor([[0.]])
        runtime.policies = {'RL-High':(policy,.75),'RL-Balanced':(policy,.5)}
        obs = dict(id='q',image_sha256='synthetic',public_question=row['question'],
                   candidates=[],owners=[],scores=[])
        logits = [[4.,0.],[0.,4.]]
        with patch('paper_p2_forward.measure',return_value=dict(logits=logits)) as raw, \
             patch('v2_r6_latency_probe.observe',return_value={'q':obs}) as tool, \
             patch('v2_r3_train.encode',return_value={}), \
             patch('v2_r4_train_and_eval.infer',return_value=([.5],[1])):
            runtime.model.return_value.logits = torch.zeros(2,1,34)
            for arm, call, expected in zip(ARMS, (False,True,False,True), (0,0,0,1)):
                values, pred, decision = runtime.pre(row, arm)
                self.assertEqual(decision, call)
                if decision:
                    pred = runtime.post(row, arm, values, pred, obs)
                self.assertEqual(pred, expected)
            self.assertEqual(raw.call_count,4)
            tool.assert_not_called()
            runtime.model.assert_called_once()

    def test_group_loads_models_once_per_required_phase(self):
        from v2_r6_latency_probe import group_trials, supported_gpu
        self.assertTrue(supported_gpu(1, 'RTX 3090', 0))
        self.assertTrue(supported_gpu(1, 'RTX 4090', 0))
        self.assertTrue(supported_gpu(1, 'other', 22*2**30))
        self.assertFalse(supported_gpu(2, 'RTX 4090', 24*2**30))
        self.assertFalse(supported_gpu(1, 'other', 21*2**30))
        rows = [dict(id='one'), dict(id='two')]
        for decisions in ((False, False), (False, True), (True, True)):
            with patch('v2_r6_latency_probe.Runtime') as runtime, \
                 patch('v2_r6_latency_probe.load_resident', side_effect=lambda fn,*args: fn(*args)), \
                 patch('v2_r2_collect.load_stack') as stack, \
                 patch('v2_r6_latency_probe.observe', side_effect=lambda rs, _: {rs[0]['id']: {}}) as obs, \
                 patch('v2_r6_latency_probe.timed', side_effect=lambda fn,*args: (fn(*args), .25)), \
                 patch('v2_r6_latency_probe.release'):
                runtime.return_value.pre.side_effect = [([],0,call) for call in decisions]
                runtime.return_value.post.return_value = 1
                records = group_trials(rows, SEEDS[0], 'RL-High')
                self.assertEqual(runtime.call_count, 1 + any(decisions))
                self.assertEqual(stack.call_count, int(any(decisions)))
                self.assertEqual(obs.call_count, sum(decisions))
                for record, call in zip(records, decisions):
                    self.assertEqual(record['seconds'], .75 if call else .25)
                    self.assertEqual(record['prediction'], int(call))

    def test_untimed_load_retries_after_competing_allocation(self):
        import torch
        from v2_r6_latency_probe import load_resident
        factory = Mock(side_effect=[torch.OutOfMemoryError('competing load'), 'resident'])
        with patch('torch.empty'), \
             patch('v2_r6_latency_probe.gpu_contended', side_effect=[False,True,True,False,False]), \
             patch('v2_r6_latency_probe.release') as release, \
             patch('v2_r6_latency_probe.sleep') as sleep:
            self.assertEqual(load_resident(factory), 'resident')
            release.assert_called_once()
            sleep.assert_called_once_with(30)
        intrinsic = Mock(side_effect=torch.OutOfMemoryError('model too large'))
        with patch('torch.empty'), patch('v2_r6_latency_probe.gpu_contended', return_value=False):
            with self.assertRaises(torch.OutOfMemoryError):
                load_resident(intrinsic)

    def fixture(self):
        def substitute(name, value):
            mock = patch(name, value)
            mock.start()
            self.addCleanup(mock.stop)

        rows = [dict(id=str(i), category='human', question='Which hand?', options=['Left','Right'])
                for i in range(110)]
        public_sha = 'synthetic public file'
        gold = {r['id']: 0 for r in rows}
        substitute('v2_r6_build_paper_bundle.population',lambda: (rows,public_sha))
        substitute('v2_r4_recount.labels',lambda split: gold)
        manifest = dict(sample(rows),public_sha256=public_sha)
        write(self.lat/'sample.json',manifest)
        trials = [dict(arm=a,seed=s,id=k,call=j>0,pre_seconds=1.,obs_seconds=j/2,post_seconds=j/2,seconds=1.+j,prediction=0)
                  for j,a in enumerate(ARMS) for s in SEEDS for k in manifest['ids']]
        (self.lat/'trials.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in trials))
        write(self.lat/'latency_metrics.json',dict(gpu='synthetic 4090',device_count=1,memory_bytes=24*2**30,arms=summarize(trials,manifest['ids'],gold)))
        modes = ('Vanilla','Circular')
        arm = dict(accuracy=.625)
        section = dict(arms={'Init':arm}, paired={'Init minus SFT-Cyclic':dict(delta_pp=.125)})
        benchmark = {size:{m:section for m in modes} for size in paper.SIZES}
        delta = {m:dict(delta_pp=.125) for m in modes}
        stats = dict(n=300,Vanilla=200,Circular=180,vs={'Hard-Rule':delta})
        four = {f'{t}/{split}/{condition}/pooled':{a:stats for a in ('SFT-Cyclic','Hard-Rule','CE-High','RL-High')}
                for t in ('local','hybrid') for split,conditions in
                [('test',['clean']),('dev',['clean','remove','flip','wrong_box'])] for condition in conditions}
        metrics = [dict(counts=dict(body=174,screen=283,pairs=121)),
                   dict(results=dict(test=benchmark)),
                   dict(three_seed_means={'test/'+size:dict(all=dict(scores={m:{'Local':arm} for m in modes}))
                                          for size in paper.SIZES}),
                   dict(scores={s:{'dev/'+t+'/clean':{m:dict(net=12) for m in modes}
                                   for t in ('local','hybrid')} for s in SEEDS}),four]
        anchors = {}
        for i,stage in enumerate(paper.ANCHORS):
            folder = self.reports/stage
            run = self.root/f'run{i}'
            name = 'metrics.json' if i else 'R0_readiness.json'
            sha = write(folder/name,metrics[i])
            protocol = dict(run=str(run))
            write(folder/'protocol.json',protocol)
            ph = write(run/'protocol.json',protocol)
            seal = {'protocol.json':ph}
            if i==0:
                seal[name] = sha
            elif i in (1,4):
                seal = dict(protocol=ph,files={'rows.json':write(run/'rows.json',[])})
                if i==4:
                    seal['fits'] = {'fit.json':write(run/'fit.json',{})}
            elif i==3:
                seal['corpus_seal.json'] = write(run/'corpus_seal.json',{'train.json':write(run/'train.json',[])})
            elif i==2:
                substitute('v2_r6_build_paper_bundle.R2',run)
            write(run/'blind/seal.json',seal)
            h = anchors[stage] = write(folder/'seal.json',seal)
            field = ('seal_sha256','blind_seal_sha256','blind_sha256','blind_sha256','seal_sha256')[i]
            write(folder/'independent_recount.json',dict(metrics_sha256=sha,**{field:h}))
        substitute('v2_r6_build_paper_bundle.ANCHORS',anchors)
        historical = dict(P6=dict(interventions=dict(results={'agent':{'vanilla':{'clean':dict(acc=.5)}}}),
                                  systems=dict(arms={'Always-Call':dict(mean_seconds=2.,p50_seconds=1.,
                                                p95_seconds=3.,measured_runs=300)})),
                          GRPO=dict(delta_pp=-1.),Fallback=dict(delta_pp=.1))
        substitute('v2_r6_build_paper_bundle.historical_sources',lambda reports: (historical,{}))
        folder = self.reports/'v2_r5_blind_consensus'
        run = self.root/'forward_run'
        write(folder/'protocol.json',dict(run=str(run)))
        public_hash = write(run/'public_manifest.json',dict(rows=[]))
        substitute('v2_r6_build_paper_bundle.PUBLIC_SHA',public_hash)
        fs = {k:write(run/k,[]) for k in forward_paths()-{'public_manifest.json'}}
        fs['public_manifest.json'] = paper.PUBLIC_SHA
        seal = dict(files={k:write(run/k,[]) for k in blind_paths()},public=paper.PUBLIC_SHA,
                    forward=write(run/'forward/manifest.json',fs),upstream=paper.ANCHORS)
        h = write(run/'blind/seal.json',seal)
        write(folder/'seal.json',seal)
        tabs = {}
        for group in ('CrossConsensus','CrossConsensus-covered','P5-312'):
            for subset,n in dict(body=174,screen=283,pairs=121,same=73,opposite=48).items():
                tabs[group+'/'+subset] = {}
                for size in paper.SIZES:
                    section = dict(arms={a:dict(accuracy=.625) for a in methods(size,group!='CrossConsensus')},
                                   paired={'Base minus SFT-Cyclic':dict(delta_pp=.125)})
                    tabs[group+'/'+subset][size] = dict(n=n,Vanilla=section,Circular=section)
        m = write(folder/'metrics.json',dict(tables=tabs,seal=h))
        write(folder/'independent_recount.json',dict(verified=True,metrics_sha256=m,blind_sha256=h))

        write(self.lat/'protocol.json',dict(sample_sha256=digest(self.lat/'sample.json'),gpu='synthetic 4090',device_count=1,memory_bytes=24*2**30,
              r5_metrics_sha256=m,upstream={k:anchors[k] for k in list(anchors)[2:]},seeds=SEEDS,arms=ARMS))
        write(self.lat/'blind_seal.json',{k:digest(self.lat/k) for k in ('protocol.json','sample.json','trials.jsonl')})
        write(self.lat/'seal.json',{k:digest(self.lat/k) for k in ('blind_seal.json','latency_metrics.json')})

    def test_complete_output_and_cell_or_chain_tampering(self):
        self.fixture()
        paper.build(self.lat,self.out,self.reports)
        audit = verify(self.lat,self.out,self.reports)
        self.assertGreater(audit['numeric_cells'],100)
        for name in paper.NAMES:
            for ext in ('md','tex','csv'):
                self.assertTrue((self.out/f'{name}.{ext}').stat().st_size>200)
        for name in paper.FIGURES:
            with Image.open(self.out/name) as im:
                self.assertEqual(im.size,(2100,1350))
                self.assertAlmostEqual(im.info['dpi'][0],300,places=1)
                colors = im.getcolors(im.width*im.height)
                self.assertGreater(sum(n for n,c in colors if c!=(255,255,255)),30000)
        # Reuse authenticated inputs for the three independent parser checks.
        cached = paper.sources(self.lat,self.reports)
        with patch('v2_r6_verify_bundle.sources',return_value=cached):
            for ext in ('csv','md','tex'):
                path = self.out/(paper.NAMES[2]+'.'+ext)
                old = path.read_bytes()
                path.write_bytes(old.replace(b'0.625',b'0.6251',1))
                with self.assertRaisesRegex(ValueError,'differs from source'):
                    verify(self.lat,self.out,self.reports)
                path.write_bytes(old)
        (self.lat/'trials.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError,'Fingerprint mismatch'):
            verify(self.lat,self.out,self.reports)
