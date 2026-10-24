"""Check real smoke evidence before freezing formal single-V3 training.

Called by pipeline_v1 accept --smoke --output RUN. Reads token-level raw,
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
    if not smoke:raise ValueError('final delivery requires independent metric/browser/process audit; use smoke gate only here')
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
