"""Publish V7 observations after actual sampled and expanded assistant visual QC.

Usage: PYTHONPATH=src python scripts/annotation/publish_tool_recovery_reviewed.py.
Reads completed V7 data, frozen sampling plan and actual signed review records.
Rejects missing/stale visual checks; withdraws wrong tools to original fallback,
keeps every question/label and original successes, and writes a new NAS dataset
plus a compact audit and browseable 774-question page. No model/API calls.
"""
import gzip,html,json,os
from collections import Counter
from copy import deepcopy
from pathlib import Path
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256

ART=Path('artifacts/tool_recovery_v7')
ALLOWED={'checked_no_clear_target_error','checked_not_adopted','reject_wrong_target','reject_expand_group'}


def withdraw(rows, original, rejected):
    result=[]
    for row in rows:
        q=row['question_id']
        if q not in rejected:result.append(row);continue
        assert original[q]['observation']['status']!='ok','Never withdraw an original preserved success'
        assert row['observation']['status']=='ok','Only adopted tools can be withdrawn'
        new=deepcopy(row)
        new['observation']=dict(original[q]['observation'],recovery_failure='assistant_rejected_wrong_target')
        new['final_visual_review']=dict(status='withdrawn',reason=rejected[q]['note'],reviewer='Codex assistant',human_review=None,evidence_verified=False,reviewed_view_sha256=rejected[q]['view']['image_sha256'])
        result.append(new)
    assert set(rejected)<=set(r['question_id'] for r in rows)
    return result


def main():
    source=Path('data/annotations/pipeline_1k_tool_recovery_v7_completed');manifest=json.loads((source/'manifest.json').read_text())
    assert sha256(source/'observations.jsonl')==manifest['observations_sha256']
    audit=json.loads((ART/'completed/independent_audit.json').read_text());assert audit['status']=='passed' and audit['questions']==774
    generated={r['question_id']:r for r in map(json.loads,gzip.open(ART/'completed/effective_generated.jsonl.gz','rt'))}
    decisions={r['question_id']:r for r in read_jsonl(ART/'completed/effective_decisions.jsonl')}
    run=Path(manifest['run']);packet=read_jsonl(run/'packet.jsonl');byid={r['question_id']:r for r in packet}
    plan=json.loads((ART/'final_check_plan.json').read_text());assert sha256(run/'packet.jsonl')==plan['packet_sha256']
    paths=[ART/'base_visual_check/assistant_checks.jsonl',ART/'group31_visual_check/assistant_checks.jsonl']
    rechecks=ART/'final_check/assistant_rechecks.jsonl'
    if rechecks.exists():paths.append(rechecks)
    reviews={}
    for p in paths:
        for r in read_jsonl(p):reviews[r['question_id']]=r
    expected={g['sample'] for g in plan['groups']}
    for group in plan['groups']:
        sample=reviews.get(group['sample'],{})
        if sample.get('review_status','').startswith('reject'):
            expected.update(group['members'])
    assert expected<=reviews.keys(),'Missing sampled or expanded actual visual checks'
    stale=[]
    for q in expected:
        r=reviews[q];g=generated[q];row=byid[q]
        assert r['review_status'] in ALLOWED and r['human_review'] is None and r['evidence_verified'] is False
        assert r['image_sha256']==row['image_sha256'] and sha256(row['image'])==row['image_sha256']
        if r['view']['image_sha256']!=g['view']['image_sha256'] or r['automatic_outcome']!=decisions[q]['outcome']:stale.append(q)
        assert sha256(g['view']['image'])==g['view']['image_sha256']
    if stale:raise ValueError('Final observations need actual recheck: '+','.join(stale))
    rejected={q:reviews[q] for q in expected if reviews[q]['review_status'].startswith('reject')}
    rows=read_jsonl(source/'observations.jsonl');original={r['question_id']:r for r in read_jsonl('data/annotations/pipeline_1k_v1/observations.jsonl')}
    final=withdraw(rows,original,rejected);assert len(final)==2600
    for row in final:
        q=row['question_id']
        if original[q]['observation']['status']=='ok':assert row==original[q]
    for q in rejected:decisions[q]=dict(decisions[q],outcome='assistant_rejected_wrong_target')
    counts=Counter(r['outcome'] for r in decisions.values());assert sum(counts.values())==774
    assert sum(r['observation']['status']=='ok' for r in final)==1826+counts['api_passed']
    for field in ['inputs','supervision']:assert sha256(manifest[field])==manifest[field+'_sha256']
    dest=Path('data/annotations/pipeline_1k_tool_recovery_v7_reviewed');dest.mkdir(exist_ok=False)
    out=ART/'reviewed';out.mkdir(exist_ok=False)
    write_jsonl(dest/'observations.jsonl',final)
    bindings={str(p.resolve()):sha256(p) for p in paths+[ART/'final_check_plan.json',source/'manifest.json',ART/'completed/independent_audit.json']}
    final_manifest=dict(manifest,version='tool_recovery_v7_assistant_reviewed',review_parent_manifest=str((source/'manifest.json').resolve()),review_parent_manifest_sha256=sha256(source/'manifest.json'),review_bindings=bindings,assistant_withdrawn=len(rejected),adopted_recoveries=counts['api_passed'],api_passed_before_visual_review=manifest['api_passed_recoveries'],api_passed_recoveries=counts['api_passed'],remaining_unavailable=774-counts['api_passed'],observations_sha256=sha256(dest/'observations.jsonl'),visual_check_limit='fixed sample plus expanded error groups; not exhaustive human review')
    write_json(dest/'manifest.json',final_manifest);write_jsonl(out/'actual_visual_checks.jsonl',[reviews[q] for q in sorted(expected)]);write_jsonl(out/'effective_decisions.jsonl',[decisions[r['question_id']] for r in packet])
    stats=dict(status='passed',questions=774,total_questions=2600,original_success_preserved=1826,adopted_recoveries=counts['api_passed'],remaining_unavailable=774-counts['api_passed'],sampled_groups=39,unique_visual_checks=len(expected),withdrawn=list(rejected),outcomes=counts,by_split={s:dict(Counter(decisions[r['question_id']]['outcome'] for r in packet if r['split']==s)) for s in ('train','dev','final')},bindings=bindings,evidence_verified=False)
    write_json(out/'independent_audit.json',stats);write_json(out/'publication.json',final_manifest)
    esc=html.escape;page=['<!doctype html><meta charset="utf-8"><title>774题工具修复最终核验</title><style>body{font-family:sans-serif}article{border:1px solid #aaa;margin:12px;padding:12px}img{max-width:48%;max-height:500px}</style><h1>774题工具修复最终核验</h1><p>失败、不确定、助手撤回均使用原图。下方生成标记保留作检查，不表示已采用。API与助手检查不冒充人工真值。</p><select onchange="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.value!==\'all\'&&e.dataset.kind!==this.value)"><option value="all">全部</option>']
    for k,n in counts.items():page.append('<option value="'+esc(k)+'">'+esc(k)+' '+str(n)+'</option>')
    page.append('</select>')
    for row in packet:
        q=row['question_id'];kind=decisions[q]['outcome'];page.append('<article data-kind="'+esc(kind)+'"><h3>'+esc(q+' '+row['split']+' '+kind)+'</h3><p>'+esc(row['question'])+'</p>')
        for path in [row['image'],generated[q]['view']['image']]:page.append('<img loading="lazy" src="'+esc(os.path.relpath(Path(path).resolve(),out))+'">')
        if q in rejected:page.append('<p>'+esc(rejected[q]['note'])+'</p>')
        page.append('</article>')
    (out/'review.html').write_text('\n'.join(page));print(json.dumps(stats,ensure_ascii=False))


if __name__=='__main__':main()
