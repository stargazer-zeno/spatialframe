"""Check real smoke evidence before freezing formal single-V3 training.

Called by pipeline_v1 accept [--smoke] --output RUN. Reads token-level raw,
trainable/serialized hashes, actual tool records and completed reloads; writes
acceptance only when every dependency actually completed. Final report requires
additional independent metric/browser/process audits, not just this smoke gate.
"""
import json
import math
from pathlib import Path
from .io import read_jsonl,write_json,sha256
from .pipeline_resources import ART,ROOT,read_protocol
from .pipeline_training import saved_hash,advantages,reward
from .visual_agent_report import strict
from .pipeline_v1 import FORCED_PREFIX
from .visual_agent_dialogue import first_turn,tool_history


def acceptance(run,smoke=True):
    if not smoke:return final_acceptance(run)
    if (ART/'launch_formal.json').exists():raise ValueError('formal run already launched; do not rewrite historical smoke/freeze')
    run=Path(run).resolve();p=read_protocol()
    state=json.loads((run/'status.json').read_text())
    if state['status']!='compute_complete_acceptance_pending':raise ValueError('smoke controller incomplete')
    mapping=json.loads((run/'dependency_paths.json').read_text()) if (run/'dependency_paths.json').exists() else {}
    interface=Path(mapping.get('interface_smoke',run/'interface_smoke'))
    checks={};models={}
    for stage in ('rl_smoke','sft_smoke'):
        root=run/stage;s=json.loads((root/'training.json').read_text());init=json.loads((root/'initialization.json').read_text())
        if s['status']!='smoke_complete' or not s['effective_update'] or s['parameter_l1_change']<=0:
            raise ValueError('no effective smoke update')
        cfg=json.loads((root/'config.json').read_text())
        if cfg['protocol_sha256']!=sha256(ART/'protocol.json') or init['initial_trainable_sha256']!=p['initial_trainable_sha256']:
            raise ValueError('initialization/protocol evidence mismatch')
        if s['initial_trainable_sha256']!=p['initial_trainable_sha256'] or init['initial_adapter']!=p['initial_adapter']:
            raise ValueError('wrong common initial Agent')
        if saved_hash(root/'adapter/adapter_model.safetensors',init['trainable_parameter_order'])!=s['final_trainable_sha256']:
            raise ValueError('serialized checkpoint mismatch')
        if sha256(root/'steps.jsonl')!=s['steps_sha256']:raise ValueError('steps changed')
        checks[stage]=dict(optimizer_steps=s['optimizer_steps'],parameter_l1_change=s['parameter_l1_change'],
            positive_gradient_steps=s['positive_gradient_steps'],workflow_seconds=s['workflow_seconds'])
        models[stage]=s
    rl=read_jsonl(run/'rl_smoke/rollouts.jsonl')
    if len(rl)!=32 or models['rl_smoke']['final_reference_sha256']!=p['initial_trainable_sha256']:
        raise ValueError('incomplete rollouts/reference mutated')
    if sha256(run/'rl_smoke/rollouts.jsonl')!=models['rl_smoke']['rollouts_sha256']:raise ValueError('rollout SHA changed')
    expected_ids=p['live_ids'][:8]
    if [r['question_id'] for r in rl]!=[qid for qid in expected_ids for _ in range(4)]:raise ValueError('smoke question/order mismatch')
    steps=read_jsonl(run/'rl_smoke/steps.jsonl')
    if [r['optimizer_step'] for r in steps]!=[1,2] or [r['rollouts'] for r in steps]!=[16,32]:raise ValueError('optimizer group mismatch')
    items={r['question_id']:r for r in read_jsonl(ART/'inputs.jsonl')}
    if any(items[qid]['split'] not in ('old_train','new_train') for qid in expected_ids):raise ValueError('evaluation in smoke')
    pass_costs={k:dict(input_tokens=0,generated_tokens=0,visual_tokens=0,image_encodings=0) for k in ('generation','old_score','reference_score','update')}
    zero_groups=0
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    for start in range(0,32,4):
        group=rl[start:start+4]
        if len({r['question_id'] for r in group})!=1:raise ValueError('not question-relative group')
        rewards=[]
        for r in group:
            final=strict(r['turns'][-1]['raw']['text'])
            side=final['semantic_answer'] if final and final['action']=='answer' else None
            initial=strict(r['turns'][0]['raw']['text']);call=initial==dict(action='locate')
            if r['semantic_answer']!=side or r['tool_requests']!=int(call):raise ValueError('parse/dispatch mismatch')
            expected=float(side in ('left','right') and side==labels[r['question_id']])-.02*int(call)
            if r['reward']!=expected:raise ValueError('reward mismatch')
            rewards.append(expected)
            item=items[r['question_id']]
            if r['turns'][0]['history']!=[first_turn(item['image'],item['question'])]:raise ValueError('RL prompt mismatch')
            if r['tool']:
                t=r['tool'];actual=json.loads(Path(t['actual_record']).read_text())
                if t['execution_mode']!='actual_on_demand' or sha256(t['actual_record'])!=t['actual_sha256']:raise ValueError('RL actual tool identity')
                if actual['image_sha256']!=item['image_sha256'] or actual['question']!=item['question']:raise ValueError('RL tool input mismatch')
                if t['status']=='ok' and sha256(t['view_path'])!=t['view_sha256']:raise ValueError('RL V3 identity mismatch')
                if r['turns'][-1]['history']!=tool_history(item['image'],item['question'],t):raise ValueError('RL observation not in final context')
            for t in r['turns']:
                raw=t['raw'];n=raw['generated_tokens']
                if raw['forced_prefix'] or n!=len(raw['completion_ids']) or raw['input_tokens']!=len(raw['input_ids']):raise ValueError('mask/token identity')
                if len(raw['sampling_logprobs'])!=n:raise ValueError('sampling probability coverage')
                for kind,cost in pass_costs.items():
                    cost['input_tokens']+=raw['input_tokens']*n+n*(n-1)//2
                    cost['generated_tokens']+=n
                    cost['visual_tokens']+=raw['visual_tokens'] if kind=='generation' else raw['visual_tokens_per_pass']*n
                    cost['image_encodings']+=raw['image_encodings'] if kind=='generation' else raw['images_per_pass']*n
                if len(t['old_logprobs'])!=n or len(t['reference_logprobs'])!=n:raise ValueError('probability coverage')
                if any(not math.isfinite(v) for v in t['old_logprobs']+t['reference_logprobs']):raise ValueError('nonfinite probabilities')
                if max(abs(a-b) for a,b in zip(t['old_logprobs'],raw['sampling_logprobs']))>1e-5:raise ValueError('sampling probability drift')
                if r['optimizer_step']==1 and t['old_logprobs']!=t['reference_logprobs']:raise ValueError('initial reference is not same policy')
        expected,std=advantages(rewards);zero_groups+=int(std==0)
        if any(abs(r['advantage']-a)>1e-7 or abs(r['reward_std']-std)>1e-7 for r,a in zip(group,expected)):raise ValueError('advantage mismatch')
    if pass_costs!=models['rl_smoke']['pass_costs'] or zero_groups!=models['rl_smoke']['zero_variance_groups']:raise ValueError('RL token/cost/zero variance mismatch')
    if steps[-1]['workflow_seconds']!=models['rl_smoke']['workflow_seconds']:raise ValueError('workflow sum mismatch')
    actual=0;statuses=set();autonomous=0
    for path in (interface,run/'rl_reload',run/'sft_reload'):
        status=json.loads((path/'status.json').read_text());rows=read_jsonl(path/'raw.jsonl')
        if path.name in ('rl_reload','sft_reload'):
            cfg=json.loads((path/'config.json').read_text())
            stage='rl_smoke' if path.name=='rl_reload' else 'sft_smoke'
            if cfg.get('loaded_lora_sha256')!=models[stage]['final_trainable_sha256']:raise ValueError('reload weights differ')
        if status['status']!='complete' or len(rows)!=12 or sha256(path/'raw.jsonl')!=status['raw_sha256']:raise ValueError('incomplete interface/reload')
        for r in rows:
            if r['mode']=='C0_FORCED_ANSWER':
                raw=r['turns'][0]['raw']
                if raw['forced_prefix']!=FORCED_PREFIX or raw['text']!=FORCED_PREFIX+raw['generated_text'] or r['reason']:
                    raise ValueError('forced answer train smoke failed')
            if r['tool']:
                t=r['tool'];actual+=1;statuses.add(t['status']);autonomous+=int(r['mode']=='DYNAMIC')
                if t['execution_mode']!='actual_on_demand' or sha256(t['actual_record'])!=t['actual_sha256']:raise ValueError('not real backend')
                if t['status']=='ok' and sha256(t['view_path'])!=t['view_sha256']:raise ValueError('V3 pixels changed')
    if statuses!={'ok','unavailable'} or autonomous==0:raise ValueError('actual success/failure/autonomous coverage missing')
    result=dict(status='passed',run=str(run),protocol_sha256=sha256(ART/'protocol.json'),
        training=checks,actual_tool_requests=actual,actual_autonomous_requests=autonomous,
        sampler_old_reference_mask_verified=True,save_reload_verified=True,
        numerical_path='BF16 no-cache exact-prefix/single-logit scoring; per-token backward',
        error_tolerance=1e-5,formal_not_started=True,evidence_verified=False)
    write_json(ART/'smoke_acceptance.json',result)
    core=['src/mirrorframe/'+name for name in ('pipeline_v1.py','pipeline_resources.py','pipeline_training.py','visual_agent_dialogue.py','trajectory_dialogue.py','model.py','visual_assistance.py','query_repair_v3.py','fixed_tools.py')]
    core.append('scripts/run_pipeline_v1.py')
    write_json(ART/'formal_freeze.json',dict(protocol_sha256=sha256(ART/'protocol.json'),smoke_acceptance_sha256=sha256(ART/'smoke_acceptance.json'),
        core_sources={name:sha256(ROOT/name) for name in core},
        numerical_path=result['numerical_path'],probability_tolerance=1e-5,
        use_cache_during_rl=False,encoder_cache=False,
        cost_rule='pass_costs includes every repeated prefix and actual encoding; summary input_tokens is only generation prefix count, not all-pass total',
        inference='unchanged historical BF16 cached greedy for all three checkpoints',
        frozen_before_formal_evaluation=True,formal_not_started=True))
    return result


def final_acceptance(run):
    """Return an explicit incomplete result for unavailable final dependencies."""
    try:return _verify_formal(run)
    except FileNotFoundError as exc:
        result=dict(status='not_complete',run=str(Path(run).resolve()),missing=[str(exc.filename)])
        write_json(ART/'acceptance.json',result)
        return result


def _verify_formal(run):
    """Verify complete formal evidence without rewriting frozen experiment files.

    Independent audits bind the raw/report hashes, browser output, tests and
    owning-host process checks. Missing evidence remains explicitly incomplete.
    """
    from .visual_training import lr_factor
    run=Path(run).resolve();p=read_protocol();missing=[];checks={}
    def read(path):return json.loads(Path(path).read_text())
    state=read(run/'status.json')
    if state['status']!='compute_complete_acceptance_pending':
        return dict(status='not_complete',run=str(run),missing=['completed formal compute'],actual_status=state['status'])
    expected_stages=['rl','sft','forced_V640','forced_Agent','evaluation_RL','evaluation_SFT','live_Agent','live_RL','live_SFT']
    if [x['stage'] for x in state['completed']]!=expected_stages or any(x['exit_code'] for x in state['completed']):
        raise ValueError('formal dependency order/failure mismatch')
    required=[run/stage/name for stage in ('rl','sft') for name in ('training.json','initialization.json','config.json','steps.jsonl','adapter/adapter_model.safetensors')]
    required += [run/'rl/rollouts.jsonl',run/'sft_budget.json',run/'sft/budget.json',ROOT/'docs/method_pipeline_v1.md',ROOT/'docs/pipeline_runbook.md']
    missing=[str(path) for path in required if not path.exists()]
    if missing:return dict(status='not_complete',run=str(run),missing=missing)
    freeze=read(ART/'formal_freeze.json')
    for name,digest in freeze['core_sources'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('frozen execution source changed: '+name)
    training={};steps={}
    for stage in ('rl','sft'):
        root=run/stage;t=read(root/'training.json');init=read(root/'initialization.json');cfg=read(root/'config.json')
        if t['status']!='training_complete' or not t['effective_update']:raise ValueError('formal training not effectively complete')
        if t['initial_trainable_sha256']!=p['initial_trainable_sha256'] or init['initial_adapter']!=p['initial_adapter']:
            raise ValueError('formal training did not start at common Agent')
        if cfg['smoke'] or cfg['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('formal config mismatch')
        for source,digest in cfg['provenance']['source_sha256'].items():
            if sha256(root/'source_snapshot'/source)!=digest:raise ValueError('training source snapshot changed')
        for source,digest in freeze['core_sources'].items():
            if source.startswith('src/') and cfg['provenance']['source_sha256'][Path(source).name]!=digest:
                raise ValueError('training runtime differs from frozen core')
        if saved_hash(root/'adapter/adapter_model.safetensors',init['trainable_parameter_order'])!=t['final_trainable_sha256']:
            raise ValueError('saved formal weights mismatch')
        if sha256(root/'steps.jsonl')!=t['steps_sha256']:raise ValueError('training steps changed')
        steps[stage]=read_jsonl(root/'steps.jsonl');training[stage]=t
        if [s['optimizer_step'] for s in steps[stage]]!=list(range(1,t['optimizer_steps']+1)):
            raise ValueError('optimizer steps missing/reordered')
        if any(not math.isfinite(s['gradient_norm']) for s in steps[stage]):raise ValueError('nonfinite gradient')
        if sum(s['learning_rate']>0 for s in steps[stage])!=t['nonzero_lr_updates'] or sum(s['learning_rate']>0 and s['gradient_norm']>0 for s in steps[stage])!=t['positive_gradient_steps']:
            raise ValueError('effective step counts differ')
    rl=read_jsonl(run/'rl/rollouts.jsonl');t=training['rl']
    if t['optimizer_steps']!=320 or t['rollouts']!=5120 or t['question_visits']!=1280 or len(rl)!=5120:
        raise ValueError('formal RL budget incomplete')
    if [r['question_id'] for r in rl]!=[qid for qid in p['train_order'] for _ in range(4)]:raise ValueError('formal train visits/order differ')
    if sha256(run/'rl/rollouts.jsonl')!=t['rollouts_sha256'] or t['final_reference_sha256']!=p['initial_trainable_sha256']:
        raise ValueError('RL raw/reference identity mismatch')
    from .pipeline_resources import Replay
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    items={r['question_id']:r for r in read_jsonl(ART/'inputs.jsonl')};provider=Replay(p);replayed={}
    pass_costs={k:dict(input_tokens=0,generated_tokens=0,visual_tokens=0,image_encodings=0) for k in ('generation','old_score','reference_score','update')}
    token_count=zero_groups=0
    for offset in range(0,len(rl),4):
        group=rl[offset:offset+4];rewards=[]
        for index,r in enumerate(group,offset):
            if r['optimizer_step']!=index//16+1 or r['rollout']!=index%4:raise ValueError('on-policy grouping mismatch')
            initial=strict(r['turns'][0]['raw']['text']);call=initial==dict(action='locate')
            final=strict(r['turns'][-1]['raw']['text']);side=final.get('semantic_answer') if final else None
            expected=float(side in ('left','right') and side==labels[r['question_id']])-.02*int(call)
            if r['reward']!=expected or r['tool_requests']!=int(call) or bool(r['tool'])!=call or len(r['turns'])!=1+int(call) or r['semantic_answer']!=side:
                raise ValueError('formal reward/dispatch mismatch')
            item=items[r['question_id']]
            if r['turns'][0]['history']!=[first_turn(item['image'],item['question'])]:raise ValueError('formal RL original prompt mismatch')
            if call:
                if r['question_id'] not in replayed:replayed[r['question_id']]=provider(item['image'],item['question'])
                registered=replayed[r['question_id']]
                for key in ('status','view_path','view_sha256','failure_kind','execution_mode','execution_key','execution_sha256','exact_key','cache_hits','current_backend_calls'):
                    if r['tool'].get(key)!=registered.get(key):raise ValueError('formal RL replay differs')
                if r['turns'][-1]['history']!=tool_history(item['image'],item['question'],r['tool']):raise ValueError('formal RL tool context differs')
            rewards.append(expected)
            for turn in r['turns']:
                raw=turn['raw'];n=raw['generated_tokens'];token_count+=n
                if raw['forced_prefix'] or len(raw['input_ids'])!=raw['input_tokens'] or len(raw['completion_ids'])!=n or any(len(turn[key])!=n for key in ('old_logprobs','reference_logprobs')):
                    raise ValueError('formal generated-token mask/probability coverage')
                for kind,cost in pass_costs.items():
                    cost['input_tokens']+=raw['input_tokens']*n+n*(n-1)//2;cost['generated_tokens']+=n
                    cost['visual_tokens']+=raw['visual_tokens'] if kind=='generation' else raw['visual_tokens_per_pass']*n
                    cost['image_encodings']+=raw['image_encodings'] if kind=='generation' else raw['images_per_pass']*n
                if len(raw['sampling_logprobs'])!=n or max(abs(a-b) for a,b in zip(raw['sampling_logprobs'],turn['old_logprobs']))>1e-5:
                    raise ValueError('formal sampling/old probability mismatch')
                if any(not math.isfinite(v) for v in raw['sampling_logprobs']+turn['old_logprobs']+turn['reference_logprobs']):raise ValueError('nonfinite formal probabilities')
                if r['optimizer_step']==1 and turn['old_logprobs']!=turn['reference_logprobs']:raise ValueError('initial reference differs')
        adv,std=advantages(rewards);zero_groups+=int(std==0)
        if any(not math.isfinite(r['advantage']) or not math.isfinite(r['reward_std']) or abs(r['advantage']-a)>1e-7 or abs(r['reward_std']-std)>1e-7 for r,a in zip(group,adv)):raise ValueError('formal advantages mismatch')
    if token_count!=t['supervised_tokens'] or zero_groups!=t['zero_variance_groups']:raise ValueError('formal token/zero-variance counts differ')
    if pass_costs!=t['pass_costs']:raise ValueError('formal repeated-prefix model costs differ')
    for s in steps['rl']:
        if any(not math.isfinite(s[k]) for k in ('loss','mean_kl','initial_ratio_max_abs_error')) or s['learning_rate']!=1e-6*lr_factor(s['optimizer_step'],320,8) or s['initial_ratio_max_abs_error']>1e-5:
            raise ValueError('formal RL schedule/ratio drift')
    budget=read(run/'sft_budget.json');sft_budget=read(run/'sft/budget.json');sft=training['sft']
    if budget['rl_training_sha256']!=sha256(run/'rl/training.json') or budget['budget_seconds']!=t['workflow_seconds'] or sft_budget['sha256']!=sha256(run/'sft_budget.json'):
        raise ValueError('SFT time budget not bound to completed RL')
    estimate=budget['sft_smoke_seconds_per_step'];total=max(9,math.ceil(budget['budget_seconds']/estimate))
    if sft_budget['schedule_total_steps']!=total or sft['budget_seconds']!=budget['budget_seconds']:raise ValueError('SFT budget/scheduler mismatch')
    if sft['workflow_seconds']+estimate/2<budget['budget_seconds'] or (len(steps['sft'])>1 and steps['sft'][-2]['workflow_seconds']+estimate/2>=budget['budget_seconds']):
        raise ValueError('SFT stopping was not first complete step near frozen budget')
    dataset=read_jsonl(p['dataset']);count=0
    for step in steps['sft']:
        if step['learning_rate']!=1e-6*lr_factor(min(step['optimizer_step'],total),total,8):raise ValueError('SFT schedule differs')
        if len(step['microbatches'])!=8:raise ValueError('SFT accumulation differs')
        for micro in step['microbatches']:
            row=dataset[count%len(dataset)];count+=1
            if micro['micro_step']!=count or any(micro[k]!=row[k] for k in ('question_id','task','weight')):
                raise ValueError('SFT original supervised order/weights differ')
    if count!=sft['micro_steps']:raise ValueError('SFT exposure count mismatch')
    checks.update(formal_training=True,rl_rollouts=len(rl),sft_micro_steps=count,same_initialization=True,budget=True)
    outputs=ART/'results'
    required=[outputs/'metrics.json',outputs/'costs.json',outputs/'verification.json',outputs/'source_manifest.json',outputs/'review.html',outputs/'report.md',ART/'model_index.json',ART/'compact_manifest.json']
    missing.extend(str(f.relative_to(ART)) for f in required if not f.exists())
    if not missing:
        from .visual_sft_eval import checkpoint_identity
        if read(ART/'compact_manifest.json')['full_run']!=str(run):raise ValueError('report belongs to another formal run')
        if read(outputs/'costs.json')['training']!=training:raise ValueError('report training costs belong to another run')
        models=read(ART/'model_index.json')
        if models['RL']!=checkpoint_identity(run/'rl/adapter') or models['SFT']!=checkpoint_identity(run/'sft/adapter'):
            raise ValueError('model index belongs to another run')
        verification=read(outputs/'verification.json')
        if verification['main_units']!=4410 or verification['v640_anchor']!=490:raise ValueError('reported main denominator differs')
        for relative,entry in read(ART/'compact_manifest.json')['files'].items():
            if sha256(ART/relative)!=entry['sha256']:raise ValueError('compact evidence changed')
        sources=read(outputs/'source_manifest.json')
        expected_sources=dict(Agent=run/'forced_Agent',V640=run/'forced_V640',RL=run/'evaluation_RL',SFT=run/'evaluation_SFT')
        expected_sources.update({name:run/name for name in ('live_Agent','live_RL','live_SFT')})
        from .pipeline_resources import PARENT
        expected_sources['Agent_historical_fixed_dynamic']=Path(read(PARENT/'artifacts/visual_agent_sft_v1/delivery.json')['run'])/'evaluation_Agent'
        if set(sources)!=set(expected_sources) or any(Path(sources[k]['path']).resolve()!=v.resolve() for k,v in expected_sources.items()):
            raise ValueError('source table not bound to this formal run and accepted baseline')
        for entry in sources.values():
            if sha256(Path(entry['path'])/'raw.jsonl')!=entry['raw_sha256']:raise ValueError('original raw changed after reporting')
        expected_environment=read(run/'forced_Agent/config.json')['provenance']
        for stage in ('rl','sft'):
            actual=read(run/stage/'config.json')['provenance']
            if any(actual[k]!=expected_environment[k] for k in ('python','packages','model_metadata_sha256','weight_files')):
                raise ValueError('training/evaluation environments differ')
        bindings={
            'independent_audit.json':dict(protocol_sha256=sha256(ART/'protocol.json'),labels_sha256=sha256(p['labels']),metrics_sha256=sha256(outputs/'metrics.json'),costs_sha256=sha256(outputs/'costs.json'),source_manifest_sha256=sha256(outputs/'source_manifest.json'),main_units=4410,v640_anchor=490,cells_verified=50,comparisons_verified=40),
            'browser_verification.json':dict(review_sha256=sha256(outputs/'review.html')),
            'process_verification.json':dict(run=str(run)),
            'method_audit.json':dict(method_sha256=sha256(ROOT/'docs/method_pipeline_v1.md'),runbook_sha256=sha256(ROOT/'docs/pipeline_runbook.md')),
            'tests_final.json':dict(status='passed')}
        for name,expected in bindings.items():
            path=ART/name
            if not path.exists():missing.append(name);continue
            audit=read(path)
            if audit.get('status')!='passed' or any(audit.get(k)!=v for k,v in expected.items()):raise ValueError('final evidence not bound to this result: '+name)
            if name=='browser_verification.json' and (audit.get('cards')!=490 or not audit.get('images_decoded') or audit.get('page_errors')!=[] or not audit.get('filters_and_raw_verified') or not audit.get('url','').startswith('http://127.0.0.1:')):
                raise ValueError('browser evidence incomplete')
            if name=='browser_verification.json':
                from html.parser import HTMLParser
                class Images(HTMLParser):
                    def __init__(self):super().__init__();self.sources=set()
                    def handle_starttag(self,tag,attrs):
                        if tag=='img':self.sources.add(dict(attrs)['src'])
                page=Images();page.feed((outputs/'review.html').read_text())
                if audit['images_decoded']!=len(page.sources):raise ValueError('not all unique review images decoded')
            if name=='process_verification.json' and (audit.get('compute_running') is not False or audit.get('gpu_waiters') is not False or not audit.get('owning_host_verified')):
                raise ValueError('task compute still running/unverified')
            if name=='tests_final.json':
                if sha256(audit['log'])!=audit['log_sha256'] or not audit.get('source_sha256'):raise ValueError('final tests evidence incomplete')
                if '\nOK\n' not in Path(audit['log']).read_text():raise ValueError('full test log did not pass')
                if audit.get('command')!=[p['environment_python'],'-m','unittest','discover','-s','tests','-v']:
                    raise ValueError('test command was not complete unittest discovery')
                source_files={str(f.relative_to(ROOT)) for folder in ('src/mirrorframe','scripts','tests') for f in (ROOT/folder).glob('*.py')}
                if set(audit['source_sha256'])!=source_files:raise ValueError('final tests source inventory incomplete')
                for source,digest in audit['source_sha256'].items():
                    if sha256(ROOT/source)!=digest:raise ValueError('source changed after final tests')
    result=dict(status='not_complete' if missing else 'passed',run=str(run),checks=checks,missing=missing,
        protocol_sha256=sha256(ART/'protocol.json'),formal_freeze_sha256=sha256(ART/'formal_freeze.json'),evidence_verified=False)
    write_json(ART/'acceptance.json',result)
    return result
