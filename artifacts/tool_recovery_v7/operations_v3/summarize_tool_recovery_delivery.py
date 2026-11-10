"""Recount full recovery outcomes, operational failures and physical API usage.

Usage: PYTHONPATH=src python scripts/annotation/summarize_tool_recovery_delivery.py
 --run RUN --out JSON. Read-only raw recount after report completion; distinguishes
reused responses, fresh requests, missing usage and model/transport failure stages.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from mirrorframe.io import read_jsonl,write_json,sha256


def summarize(run,out):
    run=Path(run).resolve();status=json.loads((run/'report_status.json').read_text())
    assert status['status']=='complete' and status['sha256']==sha256(run/'decisions.jsonl')
    packet=read_jsonl(run/'packet.jsonl');assert len(packet)==774
    read=lambda name:{r['question_id']:r for r in read_jsonl(run/name)}
    loc=read('localizations.jsonl');can=read('candidates.jsonl');sel=read('selections.jsonl');aud=read('audits.jsonl');dec=read('decisions.jsonl');gen=read('generated.jsonl')
    old={r['question_id']:r for r in read_jsonl('data/annotations/pipeline_1k_v1/observations.jsonl')}
    failures=Counter();by_old=defaultdict(Counter);by_split=defaultdict(Counter);by_kind=defaultdict(Counter)
    for row in packet:
        q=row['question_id'];d=dec[q]['outcome'];a=loc[q]['result'];b=sel[q]['result']
        if d=='api_passed':reason=d
        elif a['status']!='ok':reason='localization_api_error'
        elif not a['value']['supported']:reason='localization_unsupported'
        elif not can[q]['record']['candidates']:reason='no_confident_pose_part_candidate'
        elif b['status']=='error':reason='selection_api_error'
        elif b.get('value',{}).get('candidate_id') is None:reason='referent_unresolved'
        else:reason=d
        failures[reason]+=1;by_old[old[q]['observation']['failure_kind']][d]+=1
        by_split[row['split']][reason]+=1;by_kind[can[q]['record']['kind']][reason]+=1
    physical={
        'localization':[a for r in loc.values() if not r.get('api_reused') for a in r['attempts']],
        'selection':[a for r in sel.values() for a in r['attempts']],
        'audit':[a for r in aud.values() for a in r['attempts']]}
    usage={}
    for stage,attempts in physical.items():
        usage[stage]=dict(requests=len(attempts),errors=sum(a['status']!='ok' for a in attempts),request_seconds=sum(a['seconds'] for a in attempts),reported_tokens=sum(a.get('raw',{}).get('usage',{}).get('total_tokens',0) or 0 for a in attempts),missing_usage_records=sum(not a.get('raw',{}).get('usage') for a in attempts))
    received_models=Counter(a.get('raw',{}).get('model','not_returned') for attempts in physical.values() for a in attempts)
    summary=json.loads((run/'summary.json').read_text())
    assert failures['api_passed']==summary['outcomes'].get('api_passed',0) and sum(failures.values())==774
    assert sum(s['requests'] for s in usage.values())==summary['physical_api_requests']
    assert sum(s['reported_tokens'] for s in usage.values())==summary['physical_reported_tokens']
    write_json(out,dict(questions=774,adopted_api_passed=failures['api_passed'],remaining=774-failures['api_passed'],reason_counts=failures,by_old_failure=by_old,by_split=by_split,by_target_kind=by_kind,
        new_physical_api_usage=usage,reused_localizations=sum(bool(r.get('api_reused')) for r in loc.values()),associated_reused_attempts=sum(len(r['attempts']) for r in loc.values() if r.get('api_reused')),returned_model_strings=received_models,
        raw_sha256={p.name:sha256(p) for p in [run/x for x in ['packet.jsonl','localizations.jsonl','candidates.jsonl','selections.jsonl','generated.jsonl','audits.jsonl','decisions.jsonl']]},
        evidence_verified=False,note='API pass is machine review, not human accuracy. Missing usage is unknown, not zero billed cost; no currency amount inferred.'))
    print(dict(failures))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();summarize(a.run,a.out)
