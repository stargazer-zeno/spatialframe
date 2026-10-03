"""Machine-assisted single-human review. Not independent evidence annotation."""
from datetime import datetime
from collections import Counter
import json
from pathlib import Path
from .annotations import index_unique, validate_annotation
from .geometry import screen_relation
from .io import read_jsonl, write_json, write_jsonl

PROTOCOL = 'assisted_single_human_v1'
IMMUTABLE = ('sample_id', 'image', 'question', 'image_width', 'image_height', 'protocol', 'packet_id', 'machine', 'anchor_keys', 'original_index')
FIELDS = ('target_box','owner_box','keypoints','identity','answerable','visibility','target_description','owner_description','difficulty_tags','notes','pair_questions','pair_verified')

def read_blind(path):
    rows=read_jsonl(path)
    for r in rows:
        if set(r)&{'answer','options','semantic_answer','body_identity','gold'}:
            raise ValueError('blind packet contains gold/options')
    index_unique(rows)
    return rows

def validate_review(row, original):
    errors=[]
    for k in IMMUTABLE:
        if row.get(k)!=original.get(k): errors.append('changed protected field: '+k)
    if row.get('status')!='human_reviewed':errors.append('not human reviewed')
    if row.get('protocol')!=PROTOCOL:errors.append('wrong protocol')
    human=row.get('human_review') or {}
    if not isinstance(human,dict):return errors+['invalid human review']
    if not isinstance(human.get('reviewer_id'),str) or not human['reviewer_id'].strip():errors.append('human reviewer required')
    try: datetime.fromisoformat(human.get('reviewed_at', '').replace('Z', '+00:00'))
    except (ValueError, AttributeError, TypeError): errors.append('valid review time required')
    snapshot={k:row.get(k) for k in FIELDS}
    if human.get('confirmed_fields')!=snapshot:errors.append('record edited after confirmation')
    errors+=validate_annotation({**row,'status':'submitted','annotator_id':human.get('reviewer_id')})
    if row.get('evidence_verified') is not False:errors.append('must not claim independent evidence')
    return errors

def review_file(packet,submission,out):
    base=index_unique(read_jsonl(packet));rows=index_unique(read_jsonl(submission))
    if set(rows)!=set(base):raise ValueError('submission must cover exactly this packet')
    items=[{'sample_id':sid,'errors':validate_review(r,base[sid])} for sid,r in rows.items()]
    valid_ids=[item['sample_id'] for item in items if not item['errors']]
    changed=Counter();changed_rows=0
    for sid in valid_ids:
        original_fields=base[sid]['machine'].get('initial_fields',{})
        fields=[k for k,v in original_fields.items() if rows[sid].get(k)!=v]
        changed.update(fields);changed_rows+=bool(fields)
    result={'reviewed_changed_records':changed_rows,'reviewed_change_rate':changed_rows/len(valid_ids) if valid_ids else None,
        'changed_field_counts':dict(changed),'note':'Change rate is relative to machine prefill, not independent accuracy.',
        'protocol':PROTOCOL,'total':len(items),'human_reviewed_valid':sum(not r['errors'] for r in items),'independent_evidence':False,'items':items}
    if Path(out).exists():raise ValueError('output exists; choose new filename')
    write_json(out,result);return result

def export_reviewed_pairs(packet,submission,selection,out):
    base=index_unique(read_jsonl(packet));rows=index_unique(read_jsonl(submission));sel=index_unique(read_jsonl(selection))
    if set(rows)!=set(base):raise ValueError('submission must cover exactly this packet')
    result=[];skipped=[]
    for sid,row in rows.items():
        errors=validate_review(row,base[sid])
        if errors:skipped.append({'sample_id':sid,'reason':'invalid_or_unreviewed','errors':errors});continue
        if not row['answerable']:skipped.append({'sample_id':sid,'reason':'unanswerable'});continue
        source=sel[sid]
        if row['image']!=source['image']:raise ValueError('selection image mismatch')
        keys=('left_shoulder','right_shoulder') if source['part']=='human_upper_limb' else ('left_hip','right_hip')
        points=[row['keypoints'].get(k) for k in keys]
        if any(p is None for p in points):skipped.append({'sample_id':sid,'reason':'anchor_not_visible'});continue
        anchor=[sum(p[i] for p in points)/2 for i in (0,1)]
        screen=screen_relation(row['target_box'],anchor,max(2,.02*(row['owner_box'][2]-row['owner_box'][0])))
        if screen=='unknown':skipped.append({'sample_id':sid,'reason':'near_screen_boundary'});continue
        qs=row.get('pair_questions') or {}
        if row.get('pair_verified') is not True or any(not isinstance(qs.get(k),str) or not qs[k].strip() for k in ('body','screen')):
            skipped.append({'sample_id':sid,'reason':'pair_not_confirmed'});continue
        for frame,answer in [('body',row['identity']),('screen',screen)]:
            result.append({'sample_id':sid+'_'+frame,'pair_id':sid,'source_group':source['source_group'],'split':source['pilot_split'],
                'image':row['image'],'family':'human2','frame':frame,'question':qs[frame],'semantic_answer':answer,
                'target_box':row['target_box'],'owner_box':row['owner_box'],'body_identity':row['identity'],'keypoints':row['keypoints'],'anchor':anchor,
                'protocol':PROTOCOL,'label_origin':'machine_assisted_human_reviewed','evidence_verified':False,
                'human_review':row['human_review'],'machine':row['machine']})
    if Path(out).exists():raise ValueError('output exists; choose new filename')
    write_jsonl(out,result);report={'protocol':PROTOCOL,'pairs':len(result)//2,'skipped':skipped,'independent_evidence':False};write_json(str(out)+'.report.json',report);return report

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['review','export-pairs','ui']);p.add_argument('--packet',required=True);p.add_argument('--submission');p.add_argument('--selection',default='data/pilot_v1/selection.jsonl');p.add_argument('--out',required=True);a=p.parse_args()
    if a.command=='ui':
        from .assisted_ui import build_ui
        r=build_ui(a.packet,'data/mirrorqa_dedup_v1/images',a.out)
    elif a.command=='review':r=review_file(a.packet,a.submission,a.out)
    else:r=export_reviewed_pairs(a.packet,a.submission,a.selection,a.out)
    print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
