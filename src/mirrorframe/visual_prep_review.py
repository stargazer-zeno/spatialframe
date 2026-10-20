"""Compile explicit assistant observations into pending, never accepted, records.

Usage: python -m mirrorframe.visual_prep_review. Reads frozen candidates, actual
predictions and explicit decisions; writes a derived annotation packet, labels
in a separate supervision file, and a simple local review page. Incomplete
reviews remain incomplete. No human receipts are created by this module.
"""
from collections import Counter
import html
import json
from pathlib import Path
from .io import read_jsonl,write_jsonl,write_json,sha256
from .geometry import iou,box_valid
from .annotation_sampling import disposition
from .geometry import screen_relation
import math

ROOT=Path('data/annotations/visual_assistance_prep_v1')
ART=Path('artifacts/visual_assistance_prep_v1')


def finalize_geometry(item, decision):
    """Validate an explicit visual decision; missing required anchors block a pair."""
    item['assistant_geometry_review']=decision
    item['valid_pending_pair']=False
    if not decision:
        return None
    if decision['sample_id']!=item['sample_id']:
        raise ValueError('geometry decision ID mismatch')
    if decision.get('human_review') is not None or decision.get('group_approval') is not None or decision.get('accepted') is not False:
        raise ValueError('assistant decision cannot manufacture human acceptance')
    if sha256(decision['review_sheet'])!=decision['review_sheet_sha256']:
        raise ValueError('review evidence image changed')
    import hashlib
    first=hashlib.sha256(json.dumps(item['assistant_review'],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if first!=decision['first_pass_sha256']:
        raise ValueError('first-pass decision changed after geometry review')
    if decision['status']=='excluded':
        item.update(review_status='exclude',geometry_status='excluded')
        return None
    if decision['status']!='verified' or decision['identity'] not in ('left','right'):
        raise ValueError('invalid explicit decision')
    w,h=item['image_width'],item['image_height']
    owner,target=decision['owner_box'],decision['target_box']
    if not box_valid(owner,w,h) or not box_valid(target,w,h):
        raise ValueError('invalid reviewed boxes '+item['sample_id'])
    points=decision['keypoints']
    for p in points.values():
        pos=p['position']
        if p['available']!=(pos is not None):raise ValueError('point availability mismatch')
        if pos is not None and (len(pos)!=2 or not all(math.isfinite(v) for v in pos) or not (0<=pos[0]<=w and 0<=pos[1]<=h)):
            raise ValueError('invalid reviewed point')
    proposal=item['reviewed_geometry'] or {}
    family='shoulder' if item['part']=='human_upper_limb' else 'hip'
    keys=[side+'_'+family for side in ('left','right')]
    anchors=[points[k]['position'] for k in keys]
    item['reviewed_geometry']=dict(proposal,owner_box=owner,target_box=target,keypoints=points,anchor_keys=keys,
        provenance='assistant_visual_second_pass',confidence_semantics='Original proposal score only; no confidence assigned to manual corrections',
        edges=[[a,b] for a,b in [('left_shoulder','right_shoulder'),('left_shoulder','left_elbow'),('left_elbow','left_wrist'),('right_shoulder','right_elbow'),('right_elbow','right_wrist'),('left_shoulder','left_hip'),('right_shoulder','right_hip'),('left_hip','right_hip'),('left_hip','left_knee'),('left_knee','left_ankle'),('right_hip','right_knee'),('right_knee','right_ankle')] if points[a]['available'] and points[b]['available']])
    item['review_status']='geometry_reviewed'
    answer=None
    if all(a is not None for a in anchors):
        midpoint=[sum(a[k] for a in anchors)/2 for k in (0,1)]
        answer=screen_relation(target,midpoint,max(2,.02*(owner[2]-owner[0])))
    item['geometry_status']='missing_anchors' if answer is None else 'ambiguous_screen' if answer=='unknown' else 'assistant_verified'
    item['valid_pending_pair']=item['geometry_status']=='assistant_verified'
    return dict(body_identity=decision['identity'],body_answer=decision['identity'],screen_answer=answer,
        label_origin='assistant_visual_second_pass',geometry_status=item['geometry_status'],valid_pending_pair=item['valid_pending_pair'])


def compile_pending():
    from .visual_prep_batches import combined,batches
    rows,selected,predictions=combined()
    raw_sources=[dict(file=str(ART/'preannotation_predictions.jsonl'),sha256=sha256(ART/'preannotation_predictions.jsonl'))]
    raw_files={r['sample_id']:raw_sources[0]['file'] for r in read_jsonl(ROOT/'blind_packet.jsonl')}
    for batch in batches():
        if batch['status']=='preannotated':
            raw_sources.append(dict(file=batch['raw'],sha256=batch['raw_sha256']))
            raw_files.update({r['sample_id']:batch['raw'] for r in read_jsonl(batch['packet'])})
    selection={r['sample_id']:r for r in selected};raw={r['sample_id']:r for r in predictions}
    decisions=read_jsonl(ROOT/'assistant_review.jsonl');reviews={r['sample_id']:r for r in decisions}
    if len(reviews)!=len(decisions):raise ValueError('duplicate assistant decisions')
    if set(reviews)-set(selection):raise ValueError('unknown reviewed ID')
    geometry_path=ROOT/'assistant_geometry_review.jsonl'
    geometry_decisions=read_jsonl(geometry_path) if geometry_path.exists() else []
    final={r['sample_id']:r for r in geometry_decisions}
    if len(final)!=len(geometry_decisions) or set(final)-set(selection):raise ValueError('duplicate or unknown geometry decision')
    plan=ROOT/'processed_spotcheck_plan.json'
    if not plan.exists():plan=ROOT/'spotcheck_plan.json'
    checks={r['sample_id']:r for r in disposition(json.loads(plan.read_text()),{})}
    packet=[];supervision=[]
    for i,r in enumerate(rows,1):
        sid=r['sample_id'];d=reviews.get(sid);p=raw[sid]
        item=dict(r,part=selection[sid]['part'],source_group=selection[sid]['source_group'],destination=selection[sid]['destination'],
            automatic_prediction_ref=dict(file=raw_files[sid],sample_id=sid),
            assistant_review=d,human_review=None,group_approval=None,accepted=False,evidence_verified=False,
            spotcheck=checks[sid],review_status='not_reviewed',geometry_status='not_reviewed',reviewed_geometry=None)
        if d:
            if d['index']!=i:raise ValueError('decision ordinal mismatch')
            item['review_status']=d['assistant_disposition']
            if d['owner_box_normalized'] is not None and d['target_box_normalized'] is not None:
                w,h=r['image_width'],r['image_height']
                def pixels(box):
                    result=[v*(w if j%2==0 else h) for j,v in enumerate(box)]
                    if not box_valid(result,w,h):raise ValueError('invalid assistant box '+sid)
                    return result
                owner=pixels(d['owner_box_normalized']);target=pixels(d['target_box_normalized'])
                poses=sorted(p.get('poses',[]),key=lambda pose:-iou(owner,pose['box']))
                pose=poses[0] if poses and iou(owner,poses[0]['box'])>=.25 else None
                # This is a proposal for a reviewed association, not a runtime choice.
                points=pose['keypoints'] if pose else {}
                family='shoulder' if selection[sid]['part']=='human_upper_limb' else 'hip'
                anchors=[points.get(side+'_'+family,{}).get('position') for side in ('left','right')]
                geometry=dict(owner_box=owner,target_box=target,proposed_pose_candidate=pose['person_candidate'] if pose else None,
                    proposed_keypoints=points,anchor_keys=[side+'_'+family for side in ('left','right')],
                    association_rule='Highest IoU with explicitly drawn assistant owner; REVIEW ONLY, requires visual geometry confirmation')
                item['reviewed_geometry']=geometry
                item['geometry_status']='pending_visual_confirmation' if all(a is not None for a in anchors) else 'missing_anchors'
                # A pass in the first visual pass is not full geometric acceptance.
                od=d['owner_description'];td=d['target_description']
                body=f'{od}的{td}属于其自身的左侧还是右侧？'
                screen=f'{od}的{td}中心位于该人物双'+('肩' if family=='shoulder' else '髋')+'中点的画面左侧还是画面右侧？'
                screen_answer=None
                if all(a is not None for a in anchors):
                    midpoint=[sum(a[k] for a in anchors)/2 for k in (0,1)]
                    screen_answer=screen_relation(target,midpoint,max(2,.02*(owner[2]-owner[0])))
                supervision.append(dict(sample_id=sid,body_identity=d['identity'],body_answer=d['identity'],screen_answer=screen_answer,
                    pair_questions=dict(body=body,screen=screen),label_origin='assistant_visual_provisional',
                    geometry_status=item['geometry_status'],accepted=False,human_review=None,group_approval=None,evidence_verified=False))
        labels=finalize_geometry(item,final.get(sid))
        if labels:
            existing=next((s for s in supervision if s['sample_id']==sid),None)
            if existing is not None:existing.update(labels)
        elif final.get(sid,{}).get('status')=='excluded':
            supervision=[s for s in supervision if s['sample_id']!=sid]
        packet.append(item)
    write_jsonl(ROOT/'pending_packet.jsonl',packet);write_jsonl(ROOT/'supervision.jsonl',supervision)
    summary=dict(candidates=len(rows),preannotated=len(raw),assistant_first_pass=len(decisions),
        dispositions=dict(Counter(d['assistant_disposition'] for d in decisions)),
        geometry_status=dict(Counter(r['geometry_status'] for r in packet)),
        assistant_geometry_reviewed=len(final),fully_assistant_verified=sum(r['valid_pending_pair'] for r in packet),
        valid_pending_strata=dict(Counter(r['destination']+'/'+r['part'] for r in packet if r['valid_pending_pair'])),
        excluded=sum(r['geometry_status']=='excluded' for r in packet),
        geometry_review_sha256=sha256(geometry_path) if geometry_path.exists() else None,
        human_reviewed=0,formally_accepted=0,evidence_verified=False,
        review_sha256=sha256(ROOT/'assistant_review.jsonl'),raw_sources=raw_sources)
    write_json(ROOT/'review_summary.json',summary)
    build_page(packet,summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def build_page(packet,summary):
    sampled={g['sampled_id'] for g in json.loads((ROOT/'spotcheck_plan.json').read_text())['groups']}
    cards=[]
    for i,r in enumerate(packet,1):
        sid=r['sample_id'];status=r['review_status'];is_sample=sid in sampled
        body=html.escape(json.dumps(dict(assistant=r['assistant_review'],geometry=r['reviewed_geometry'],spotcheck=r['spotcheck']),ensure_ascii=False,indent=2))
        cards.append(f'<article data-status="{status}" data-sampled="{str(is_sample).lower()}"><h3>{i}. {html.escape(r["question"])}</h3><p>{status} · {r["geometry_status"]} · 人工未检查 · 正式接收否'+(' · 抽检项' if is_sample else '')+f'</p><img loading="lazy" src="../../data/mirrorqa_dedup_v1/images/{r["image"]}" alt="原图"><a href="../tool_views/visual_assistance_prep_v1/inspection/{(i-1)//6+1:03d}.jpg">原图/真实自动姿态对照</a><details><summary>助手初查与候选几何（未接收）</summary><pre>{body}</pre></details></article>')
    text='''<!doctype html><meta charset="utf-8"><title>视觉辅助准备核查</title><style>body{font:16px sans-serif;max-width:1100px;margin:25px auto;background:#f4f5f7}article{background:white;padding:16px;margin:16px 0;border:1px solid #ccd}img{max-width:600px;max-height:430px;display:block}pre{white-space:pre-wrap}button,select{font:inherit;padding:6px}</style><h1>视觉辅助准备 v1：核查进行中</h1><p>自动预测与助手修正分开；初查pass不是几何验证通过。人工回执0，新增接收0，evidence_verified=false。</p><p><a href="smoke_audit.json">真实smoke核验</a> · <a href="smoke_raw.jsonl">不可变raw副本</a> · <a href="smoke_reparsed.jsonl">解析修正派生记录</a> · <a href="../../data/annotations/visual_assistance_prep_v1/spotcheck_plan.json">抽检计划</a></p><select id="filter"><option value="all">全部</option><option value="sampled">抽检项</option><option value="problems">有问题/待细查</option><option value="not_reviewed">尚未核查</option></select><span id="count"></span>'''
    text+='<pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards)
    text+='''<script>const f=document.querySelector('#filter');function apply(){let n=0;for(const a of document.querySelectorAll('article')){const s=a.dataset.status;const show=f.value==='all'||f.value==='sampled'&&a.dataset.sampled==='true'||f.value==='problems'&&['exclude','needs_detail'].includes(s)||f.value==='not_reviewed'&&s==='not_reviewed';a.hidden=!show;if(show)n++;}document.querySelector('#count').textContent=' 显示 '+n+' 项';}f.onchange=apply;apply();</script>'''
    (ART/'review.html').write_text(text)

if __name__=='__main__':compile_pending()
