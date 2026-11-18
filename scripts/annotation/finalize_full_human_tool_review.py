"""Publish a versioned snapshot after fixed human-tool review and expansions.

Usage: PYTHONPATH=src python scripts/annotation/finalize_full_human_tool_review.py
--source ASSEMBLED --fixed-review REVIEW.json --tool-review REVIEW.json
--validity-run RUN --out NEW_DIR. The command validates immutable results,
withdraws visually wrong observations to original-image fallback, and removes
invalid or unresolved question pairs from trainable provisional records.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256


def audit_fixed_review(path):
    path=Path(path).resolve();run=path.parent;review=json.loads(path.read_text())
    assert review['completed_groups']==37
    assert {r['group'] for r in review['records']}==set(range(1,38))
    assert set(review['expansion_required_groups'])=={8,33,36}
    for record in review['records']:
        assert len(record['question_ids'])==len(record['result_sha256'])==len(record['observed_image_sha256'])==2
        for qid,result_hash,view_hash in zip(record['question_ids'],record['result_sha256'],record['observed_image_sha256']):
            result_path=run/'api_v1/items'/qid/'result.json';result=json.loads(result_path.read_text())
            assert sha256(result_path)==result_hash and sha256(result['image'])==view_hash
    return review


def audit_tool_reviews(paths):
    invalid=set();withdrawn={};bindings={}
    for path in map(lambda x:Path(x).resolve(),paths):
        report=json.loads(path.read_text());assert report['status']=='complete' and report['questions']==len(report['records'])
        invalid.update(report['invalid_pairs'])
        for row in report['records']:
            if row['decision']=='withdraw_observation':withdrawn[row['question_id']]=row
        bindings[str(path)]=sha256(path)
    return invalid,withdrawn,bindings


def audit_validity_run(run):
    run=Path(run).resolve();config=json.loads((run/'config.json').read_text());state=json.loads((run/'status.json').read_text())
    assert state['status']=='complete' and state['completed']==state['total']==config['images']
    queue=read_jsonl(run/'queue.jsonl');assert sha256(run/'queue.jsonl')==config['queue_sha256']
    assert len(queue)==len({r['pair_id'] for r in queue})==config['images']
    invalid=set();outcomes=Counter();records=[]
    for row in queue:
        path=run/'items'/row['pair_id']/'result.json';result=json.loads(path.read_text())
        assert result['pair_id']==row['pair_id'] and result['image_sha256']==row['image_sha256']
        assert result['question_ids']==[q['question_id'] for q in row['questions']]
        assert sha256(row['image'])==row['image_sha256'] and result['status'] in ('valid','invalid','uncertain')
        outcomes[result['status']]+=1;records.append(dict(pair_id=row['pair_id'],status=result['status'],result_sha256=sha256(path),reason=result['value']['reason']))
        if result['status']!='valid':invalid.add(row['pair_id'])
    assert outcomes==Counter(state['outcomes'])
    return invalid,records,{str(run/'config.json'):sha256(run/'config.json'),str(run/'status.json'):sha256(run/'status.json'),str(run/'queue.jsonl'):sha256(run/'queue.jsonl')},outcomes


def apply_decisions(inputs,supervision,observations,reviews,invalid_pairs,withdrawn):
    by_q={r['question_id']:r for r in inputs};invalid_q={r['question_id'] for r in inputs if r['pair_id'] in invalid_pairs}
    assert invalid_pairs<={r['pair_id'] for r in inputs}
    assert set(withdrawn)<=set(by_q) and not (set(withdrawn)&invalid_q)
    kept_inputs=[r for r in inputs if r['question_id'] not in invalid_q]
    kept_supervision=[r for r in supervision if r['question_id'] not in invalid_q]
    kept_observations=[]
    for row in observations:
        qid=row['question_id']
        if qid in invalid_q:continue
        if qid in withdrawn:
            source=by_q[qid]
            row=dict(row,observation=dict(status='unavailable',image=source['image'],failure='assistant_visual_withdrawal',withdrawn_result_sha256=withdrawn[qid]['result_sha256'],review_note=withdrawn[qid]['note'],evidence_verified=False),repair_pending=False)
        kept_observations.append(row)
    updated=[]
    for row in reviews:
        if row['id'] in invalid_pairs:
            row=dict(row,annotation_status='unresolved',question_ids=[],review_withdrawal=dict(reason='invalid_or_uncertain_after_expanded_visual_review',evidence_verified=False),accepted=False,evidence_verified=False)
        updated.append(row)
    qids={r['question_id'] for r in kept_inputs}
    assert qids=={r['question_id'] for r in kept_supervision}=={r['question_id'] for r in kept_observations}
    return kept_inputs,kept_supervision,kept_observations,updated


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True);parser.add_argument('--fixed-review',required=True)
    parser.add_argument('--tool-review',action='append',default=[],required=True);parser.add_argument('--validity-run',required=True)
    parser.add_argument('--out',required=True);args=parser.parse_args()
    source=Path(args.source).resolve();out=Path(args.out).resolve();assert not out.exists()
    summary=json.loads((source/'summary.json').read_text());assert summary['missing_tool_questions']==0
    fixed=audit_fixed_review(args.fixed_review)
    invalid,withdrawn,bindings=audit_tool_reviews(args.tool_review)
    validity_invalid,validity_records,validity_bindings,validity_outcomes=audit_validity_run(args.validity_run)
    invalid.update(validity_invalid);bindings.update(validity_bindings);bindings[str(Path(args.fixed_review).resolve())]=sha256(args.fixed_review)
    inputs=read_jsonl(source/'inputs_provisional.jsonl');supervision=read_jsonl(source/'supervision_provisional.jsonl')
    observations=read_jsonl(source/'observations.jsonl');reviews=read_jsonl(source/'review_bindings.jsonl')
    inputs,supervision,observations,reviews=apply_decisions(inputs,supervision,observations,reviews,invalid,withdrawn)
    out.mkdir(parents=True);core.jsonl(out/'inputs_provisional.jsonl',inputs);core.jsonl(out/'supervision_provisional.jsonl',supervision)
    core.jsonl(out/'observations.jsonl',observations);core.jsonl(out/'review_bindings.jsonl',reviews)
    (out/'dispositions.jsonl').write_bytes((source/'dispositions.jsonl').read_bytes())
    (out/'required_reviews.json').write_bytes((source/'required_reviews.json').read_bytes())
    core.jsonl(out/'tools_required.jsonl',[])
    status=Counter(r['annotation_status'] for r in reviews);unresolved=[r for r in reviews if r['annotation_status']=='unresolved']
    final=dict(summary,status='human_tool_review_complete_machine_labels_provisional',created=core.now(),source=str(source),source_sha256=sha256(source/'summary.json'),questions=len(inputs),candidate_sources=len({r['pair_id'] for r in inputs}),annotation_status=status,unresolved_question_state=Counter('with_question' if r.get('annotation_has_question') else 'questionless' for r in unresolved),missing_tool_questions=0,missing_tool_categories={},stable_sample_groups=summary['required_review_groups'],final_acceptance=False,training_started=False)
    core.atom(out/'summary.json',final)
    core.atom(out/'review_audit.json',dict(status='passed',fixed_groups=fixed['completed_groups'],expanded_groups=fixed['expansion_required_groups'],invalid_or_uncertain_pairs=sorted(invalid),withdrawn_observations=sorted(withdrawn),validity_outcomes=validity_outcomes,validity_records=validity_records,bindings=bindings,human_review=False,evidence_verified=False,accepted=False))
    print(json.dumps({k:final[k] for k in ('status','inventory_images','questions','candidate_sources','annotation_status','missing_tool_questions')},ensure_ascii=False))


if __name__=='__main__':main()
