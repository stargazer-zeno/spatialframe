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
            for t in r['turns']:
                raw=t['raw'];n=raw['generated_tokens']
                if raw['forced_prefix'] or n!=len(raw['completion_ids']) or raw['input_tokens']!=len(raw['input_ids']):raise ValueError('mask/token identity')
                if len(t['old_logprobs'])!=n or len(t['reference_logprobs'])!=n:raise ValueError('probability coverage')
                if any(not math.isfinite(v) for v in t['old_logprobs']+t['reference_logprobs']):raise ValueError('nonfinite probabilities')
                if max(abs(a-b) for a,b in zip(t['old_logprobs'],raw['sampling_logprobs']))>1e-5:raise ValueError('sampling probability drift')
                if r['optimizer_step']==1 and t['old_logprobs']!=t['reference_logprobs']:raise ValueError('initial reference is not same policy')
        expected,std=advantages(rewards)
        if any(abs(r['advantage']-a)>1e-7 or abs(r['reward_std']-std)>1e-7 for r,a in zip(group,expected)):raise ValueError('advantage mismatch')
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
    return result
