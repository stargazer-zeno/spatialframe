"""Reconcile missing human summaries and diagnose full annotation without model calls.

Usage: PYTHONPATH=src python scripts/annotation/reconcile_full_tools.py --run RUN
--out NEW_DIR. Preserves frozen run, writes authoritative correction overlay and
reason queues; cannot publish accepted labels or call API/GPU.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from mirrorframe.pipeline_full import human_rows,human_pairs,check_run,validate_tool,atom,jsonl,compatible,digest,AUDIT_PROMPT,TOOL_PROMPT
from mirrorframe.io import read_jsonl,sha256


def read(p):
    return json.loads(Path(p).read_text())


def audit_pass(a):
    return a.get('status')=='ok' and a.get('value',{}).get('verdict')=='pass' and all(a['value'].get(k) is True for k in ('owner_ok','target_ok','anchors_ok'))


def finish_record(face):
    """A completed observation must not inherit the pre-execution sentinel."""
    r=dict(face)
    if r['status']=='ok':r['failure']=None
    elif r.get('failure') in (None,'candidate_not_run'):r['failure']='tool_unavailable'
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();run=Path(a.run).resolve();out=Path(a.out);assert not out.exists();out.mkdir(parents=True)
    config,_=check_run(run,'/root/nas/spatialframe/.env');packet=read_jsonl(run/'packet.jsonl');all_humans=human_rows(run)
    existing={p.parent.name for p in (run/'items').glob('*/human_tool.json')};missing=[r for r in all_humans if r['id'] not in existing]
    def fix(row):
        records=[];bindings={}
        def bound(p):bindings[str(p)]=sha256(p);return read(p)
        for q in human_pairs(run,row):
            qid=q['question_id'];base=run/'items'/qid;cp=run/'human_candidates'/(qid+'.json');cand=bound(cp)
            if cand['status']!='complete':
                assert cand['failure']=='unsupported_human_face_pose'
                face=bound(base/'tool.json');g=bound(base/'tool_geometry.json')
                if face['status']=='ok':
                    validate_tool(g['value']);audit=bound(base/'tool_audit.json');assert audit_pass(audit)
                    assert sha256(face['image'])==face['proposed_image_sha256'];bindings[face['image']]=sha256(face['image'])
                    expected=digest(dict(text=q['question'],prompt=AUDIT_PROMPT,images=[sha256(row['image']),sha256(face['image'])],model=config['model'],base_url=config['base_url']))
                    assert expected==audit['binding'],'view/audit mismatch'
                rec=dict(finish_record(face),question_id=qid,geometry_origin='api_estimate_human_face')
            else:
                sel=bound(base/'tool_select.json')
                assert sel['status']!='ok','unexpected non-face case requires separate reconstruction'
                rec=dict(question_id=qid,status='unavailable',image=row['image'],failure='selection_api_error',evidence_verified=False)
            records.append(rec)
        value=dict(id=row['id'],status='complete',observations=records,reconciliation='clear stale pre-execution failure marker; raw outcomes unchanged',source_bindings=bindings,evidence_verified=False)
        atom(out/'human_summaries'/(row['id']+'.json'),value);return value
    with ThreadPoolExecutor(max_workers=8) as pool:fixed=list(pool.map(fix,missing))
    atom(out/'reconciliation.json',dict(status='complete',run=str(run),source_sha256=sha256(__file__),previous_status=read(run/'human_tools_status.json'),expected_source_summaries=len(all_humans),existing_source_summaries=len(existing),recovered_source_summaries=len(fixed),recovered_questions=sum(len(r['observations']) for r in fixed),question_outcomes=Counter(q['status'] for r in fixed for q in r['observations']),new_api_calls=0,new_gpu_calls=0,original_run_unchanged=True,requires_overlay=True,final_review_complete=False))
    print('reconciled',len(fixed),flush=True)
    def diagnose(row):
        base=run/'items'/row['id'];ann=read(base/'annotation.json');d=dict(id=row['id'],category=row['category'],annotation_status=ann['status']);technical=[];values=[]
        for phase in ['label','verify','resolve']:
            path=base/(phase+'.json')
            if path.exists():
                x=read(path)
                if x['status']!='ok':technical.append(dict(phase=phase,error=x.get('error')))
                else:values.append(x['value'])
        if ann['status']=='unresolved':
            d['primary_reason']='technical_failure' if technical else 'semantic_uncertainty' if any(v['status']!='ok' for v in values) else 'answer_disagreement' if len({v['semantic_answer'] for v in values})>1 else 'geometry_or_structure_disagreement'
        else:d['primary_reason']='provisional'
        d['technical_errors']=technical
        if row['category']=='animal':
            t=read(base/'tool.json');d['tool_status']=t['status'];d['tool_failure']=t.get('failure');ap=base/'tool_audit.json'
            if ap.exists():
                x=read(ap);d['audit_status']=x['status'];d['audit_verdict']=x.get('value',{}).get('verdict');d['audit_reason']=x.get('value',{}).get('reason')
                if t['status']!='ok':d['tool_failure_detail']='audit_api_error' if x['status']!='ok' else 'audit_'+str(d['audit_verdict'])
            if t['status']!='ok' and 'tool_failure_detail' not in d:d['tool_failure_detail']=t.get('failure','unknown')
        return d
    with ThreadPoolExecutor(max_workers=12) as pool:diagnostics=list(pool.map(diagnose,packet))
    jsonl(out/'diagnostics.jsonl',diagnostics)
    animal=[d for d in diagnostics if d['category']=='animal'];unresolved=[d for d in diagnostics if d['annotation_status']=='unresolved']
    atom(out/'diagnosis_summary.json',dict(labels=len(diagnostics),label_outcomes=Counter(d['annotation_status'] for d in diagnostics),unresolved_primary_causes=Counter(d['primary_reason'] for d in unresolved),animal_tool_outcomes=Counter(d['tool_status'] for d in animal),animal_tool_failure_causes=Counter(d['tool_failure_detail'] for d in animal if d['tool_status']!='ok'),note='Primary buckets are operational; model disagreements are not proof of label error. API audit verdicts are not independent truth.'))
    jsonl(out/'technical_retry_candidates.jsonl',[d for d in diagnostics if d['primary_reason']=='technical_failure' or d.get('tool_failure_detail') in ('audit_api_error','api_error')])
    print('diagnosed',len(diagnostics),flush=True)


if __name__=='__main__':main()
