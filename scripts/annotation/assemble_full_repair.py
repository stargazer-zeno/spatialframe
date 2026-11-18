"""Read-only merge of frozen full annotation and versioned repair evidence.

Usage: --base RUN --repair RUN --reconciliation DIR --out NEW_DIR [--preview] [--label-overlay RUN] [--human-tools API_RUN].
Writes candidate inputs, separate labels, observation references, public missing-
tool queue and review bindings. Repeated human-tool IDs form an ordered,
identity-checked repair chain. Never publishes acceptance or writes input runs.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl,sha256


def read(path):return json.loads(Path(path).read_text())


def same_question(a,b):
    return all(a.get(k)==b.get(k) for k in ('question_id','question','image_sha256'))


def select_observation(question,old_question,observation):
    """Question text and pixels must match even when the question ID is unchanged."""
    if observation is None:return None,'missing_observation'
    if old_question is None or not same_question(question,old_question):return None,'changed_or_new_question'
    return observation,None


def historical_observation(record,question):
    """Unwrap accepted legacy schema without treating missing top-level status as failure."""
    if 'observation' not in record:return record
    assert same_question(record,question),'legacy observation identity mismatch'
    inner=record['observation'];status=inner.get('status',inner.get('tool',{}).get('status'))
    assert status in ('ok','unavailable'),'unrecognized legacy observation status'
    image=(inner.get('image') or inner.get('view_path') or inner.get('view',{}).get('image')) if status=='ok' else question['image']
    assert image,'missing legacy tool view'
    return dict(status=status,image=str(Path(image).resolve()),failure=inner.get('v8_recovery_failure',inner.get('recovery_failure',inner.get('failure_kind'))),historical_record=record,evidence_verified=False)


def load_overlay(run,base,kind,preview):
    """Bind optional derived records to their frozen public queue, never just IDs."""
    run=Path(run).resolve();cfg=read(run/'config.json')
    assert sha256(run/'queue.jsonl')==cfg['queue_sha256']
    if kind=='labels':assert Path(cfg['source']).resolve()==base
    else:
        parent=Path(cfg['parent']);assert sha256(parent/'config.json')==cfg['parent_config_sha256']
        assert Path(read(parent/'config.json')['base']).resolve()==base
    status_path=run/('labels_status.json' if kind=='labels' else 'full_status.json')
    state=read(status_path) if status_path.exists() else {'status':'not_started'}
    if not preview:assert state['status']=='complete','overlay not complete'
    rows=read_jsonl(run/'queue.jsonl');assert len(rows)==len({r['id'] for r in rows})
    return {r['id']:(run,r) for r in rows},dict(run=str(run),kind=kind,state=state,config_sha256=sha256(run/'config.json'),queue_sha256=cfg['queue_sha256'])


def verify_label_identity(row,packet,annotation,old_annotation,prior_annotation=None):
    """Allow a generated question only from an already hash-bound prior annotation.

    An inventory image can legitimately remain questionless after a blind generation
    attempt.  Such a record may be carried forward only as unresolved; it must not
    acquire a question or become a trainable provisional label through this path.
    """
    assert packet['id']==row['id'] and packet['image_sha256']==row['image_sha256']
    assert packet['category']==row['category'] and packet.get('options',[])==row.get('options',[])
    expected=row['question'] or old_annotation['question'] or (prior_annotation or {}).get('question','')
    if not expected:
        assert not packet.get('question') and not annotation.get('question'),'questionless overlay invented a question'
        assert annotation.get('status')=='unresolved','questionless overlay cannot become trainable'
        assert annotation['id']==row['id'] and annotation.get('evidence_verified') is False
        return
    assert packet['question']==expected and annotation['question']==expected,'label overlay changed original/frozen question'
    assert annotation['id']==row['id'] and annotation.get('evidence_verified') is False


def tool_overlay_identity(question,packet,result):
    expected=dict(question_id=packet['id'],question=packet['question'],image_sha256=packet['image_sha256'])
    assert result['input_identity']==expected,'result does not match frozen tool request'
    assert result['question_id']==packet['id'] and result['status'] in ('ok','unavailable')
    return same_question(question,expected)


def latest_matching_tool_overlay(question,candidates):
    """Return only the latest real execution bound to the exact current request."""
    selected=None
    for packet,result in candidates:
        if tool_overlay_identity(question,packet,result):selected=result
    return selected


def unresolved_question_state(review):
    """Classify retained source questions independently of trainable compilation."""
    return 'with_question' if review.get('annotation_has_question') else 'questionless'


def assemble(args):
    base=Path(args.base).resolve();repair=Path(args.repair).resolve();rec=Path(args.reconciliation).resolve();out=Path(args.out).resolve()
    assert not out.exists(),'preserve previous snapshots'
    config,_=core.check_run(base,core.ENV);rc=read(repair/'config.json')
    assert Path(rc['source'])==base and rc['source_config_sha256']==sha256(base/'config.json')
    states={p:read(repair/(p+'_status.json')) if (repair/(p+'_status.json')).exists() else {'status':'not_started'} for p in ('labels','tools')}
    if not args.preview:assert all(v['status']=='complete' for v in states.values()),'repair still active; use preview'
    for p,h in rc['queue_bindings'].items():assert sha256(repair/p)==h
    label_overlays={};human_overlays={};overlay_states=[]
    for kind,paths,target in [('labels',getattr(args,'label_overlay',[]) or [],label_overlays),('human_tools',getattr(args,'human_tools',[]) or [],human_overlays)]:
        for path in paths:
            entries,state=load_overlay(path,base,kind,args.preview)
            if kind=='labels':
                # Label repairs are an ordered, identity-checked chain.  A later
                # overlay may supersede an earlier record only after verification
                # against the currently bound annotation below.
                for sid,entry in entries.items():target.setdefault(sid,[]).append(entry)
            else:
                # Later complete executions may supersede an older result for the
                # same ID, but only after exact request identity verification in
                # latest_matching_tool_overlay below.
                for qid,entry in entries.items():target.setdefault(qid,[]).append(entry)
            overlay_states.append(state)
    data=Path(config['data']);inventory=read_jsonl(data/'inventory.jsonl');label_ids={r['id'] for r in read_jsonl(repair/'labels_queue.jsonl')};tool_ids={r['id'] for r in read_jsonl(repair/'tools_queue.jsonl')}
    reconciliation=read(rec/'reconciliation.json');assert Path(reconciliation['run'])==base and reconciliation['status']=='complete'
    def process(row):
        sid=row['id'];bindings={};old_ann=None;label_pending=False;tool_pending=False
        def bound(path):bindings[str(path)]=sha256(path);return read(path)
        if row['disposition']=='reused':
            pairs=[dict(r['input'],image=row['image'],image_sha256=row['image_sha256']) for r in row['reuse']]
            gold={r['input']['question_id']:r['supervision'] for r in row['reuse']}
            native={r['input']['question_id']:r.get('observation') for r in row['reuse']}
            old_pairs={q['question_id']:q for q in pairs};ann=None;ann_path=None
        elif row['disposition']=='pending':
            oldpath=base/'items'/sid/'annotation.json';old_ann=bound(oldpath)
            newpath=repair/'items'/sid/'annotation.json';ann_path=newpath if sid in label_ids and newpath.exists() else oldpath
            ann=bound(ann_path) if ann_path!=oldpath else old_ann
            label_pending=sid in label_ids and not newpath.exists()
            if sid in label_overlays:
                for overlay,packet in label_overlays[sid]:
                    op=overlay/'items'/sid/'annotation.json'
                    if op.exists():
                        candidate=bound(op);verify_label_identity(row,packet,candidate,old_ann,ann);ann=candidate;ann_path=op;label_pending=False
                    else:label_pending=True
            pairs=core.make_pairs(row,ann);old_pairs={q['question_id']:q for q in core.make_pairs(row,old_ann)}
            gold={q['question_id']:dict(question_id=q['question_id'],semantic_answer=q['semantic_answer'],accepted=False,evidence_verified=False) for q in pairs};native={}
        else:
            return dict(id=sid,category=row['category'],disposition=row['disposition'],inputs=[],supervision=[],observations=[],required_tools=[],bindings=bindings,review=None)
        if row['category']=='human':
            tp=rec/'human_summaries'/(sid+'.json')
            if not tp.exists():tp=base/'items'/sid/'human_tool.json'
            tool=bound(tp) if tp.exists() else None
            tools={q['question_id']:q for q in tool.get('observations',[])} if tool else {}
        else:
            tp=repair/'items'/sid/'tool.json';tool_pending=sid in tool_ids and not tp.exists()
            if sid not in tool_ids or not tp.exists():tp=base/'items'/sid/'tool.json'
            tool=bound(tp) if tp.exists() else None;tools={}
        obs=[];required=[];inputs=[]
        for q in pairs:
            qid=q['question_id'];inputs.append({k:v for k,v in q.items() if k!='semantic_answer'})
            if native.get(qid) is not None:
                observation=historical_observation(native[qid],q);reason=None
            elif row['category']=='animal':
                request_question=row['question'] or (old_ann or {}).get('question','')
                historical=dict(q,question=request_question,image_sha256=row['image_sha256'])
                observation,reason=select_observation(q,historical,tool)
            else:observation,reason=select_observation(q,old_pairs.get(qid),tools.get(qid))
            if qid in human_overlays:
                candidates=[];missing_overlay_result=False
                for overlay,packet in human_overlays[qid]:
                    op=overlay/'items'/qid/'result.json'
                    if op.exists():candidates.append((packet,bound(op)))
                    else:missing_overlay_result=True
                candidate=latest_matching_tool_overlay(q,candidates)
                if candidate is not None:
                    observation=candidate;reason=None
                    if candidate['status']=='ok':
                        assert sha256(candidate['image'])==candidate['proposed_image_sha256'],'tool image changed'
                elif missing_overlay_result:tool_pending=True
            if observation is None:
                required.append(dict(question_id=qid,pair_id=sid,image=row['image'],image_sha256=row['image_sha256'],question=q['question'],category=row['category'],options=q.get('options',[]),width=row['width'],height=row['height'],reason=reason))
                observation=dict(status='not_run',image=row['image'],failure=reason,evidence_verified=False)
            obs.append(dict(question_id=qid,observation=observation,repair_pending=tool_pending))
        review=dict(id=sid,category=row['category'],annotation_path=str(ann_path) if ann_path else None,annotation_status=ann['status'] if ann else 'historically_accepted',annotation_has_question=bool(ann.get('question')) if ann else bool(pairs),source_image=row['image'],image_sha256=row['image_sha256'],label_repair_pending=label_pending,tool_repair_pending=tool_pending,missing_tool_questions=len(required),question_ids=[q['question_id'] for q in pairs],bindings=bindings,accepted=False,evidence_verified=False)
        return dict(id=sid,category=row['category'],disposition=row['disposition'],inputs=inputs,supervision=list(gold.values()),observations=obs,required_tools=required,bindings=bindings,review=review)
    with ThreadPoolExecutor(max_workers=12) as pool:records=list(pool.map(process,inventory))
    out.mkdir(parents=True)
    for field,name in [('inputs','inputs_provisional'),('supervision','supervision_provisional'),('observations','observations'),('required_tools','tools_required')]:
        values=[v for r in records for v in r[field]];core.jsonl(out/(name+'.jsonl'),values)
    reviews={r['id']:r['review'] for r in records if r['review']};core.jsonl(out/'review_bindings.jsonl',reviews.values())
    plan=read(data/'spotcheck_plan.json');samples=[dict(g,record=reviews[g['sample']]) for g in plan['groups']]
    core.atom(out/'required_reviews.json',dict(groups=samples,policy=plan.get('policy','frozen 1 per 20; any error expands full group'),accepted=False))
    core.jsonl(out/'dispositions.jsonl',[{k:r[k] for k in ('id','category','disposition')} for r in records])
    ids=[q['question_id'] for r in records for q in r['inputs']];assert len(ids)==len(set(ids))
    assert set(ids)=={q['question_id'] for r in records for q in r['supervision']}
    assert set(ids)=={q['question_id'] for r in records for q in r['observations']}
    unresolved=[r['review'] for r in records if r['review'] and r['review']['annotation_status']=='unresolved']
    summary=dict(status='preview_not_final' if args.preview else 'awaiting_actual_review',created=core.now(),host=socket.gethostname(),base=str(base),repair=str(repair),reconciliation=str(rec),source_sha256=sha256(__file__),inventory_sha256=sha256(data/'inventory.jsonl'),repair_states=states,overlay_states=overlay_states,inventory_images=len(records),questions=len(ids),candidate_sources=sum(bool(r['inputs']) for r in records),annotation_status=Counter(r['review']['annotation_status'] for r in records if r['review']),unresolved_question_state=Counter(unresolved_question_state(r) for r in unresolved),missing_tool_questions=sum(len(r['required_tools']) for r in records),missing_tool_categories=Counter(x['category'] for r in records for x in r['required_tools']),required_review_groups=len(samples),stable_sample_groups=sum(not any(g['record'][k] for k in ('label_repair_pending','tool_repair_pending','missing_tool_questions')) for g in samples),final_acceptance=False,training_started=False)
    core.atom(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('base','repair','reconciliation','out'):p.add_argument('--'+n,required=True)
    p.add_argument('--label-overlay',action='append',default=[]);p.add_argument('--human-tools',action='append',default=[])
    p.add_argument('--preview',action='store_true');assemble(p.parse_args())


if __name__=='__main__':main()
