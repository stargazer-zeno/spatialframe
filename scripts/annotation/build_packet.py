"""Combine auditable detector proposals and assistant visual review; no human approval."""
import argparse,copy,hashlib,json,time
from pathlib import Path
from mirrorframe.assisted import PROTOCOL,read_blind
from mirrorframe.geometry import iou,box_valid
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256

JOINTS=['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']
def match_pose(owner, prediction,w,h):
    candidates=prediction.get('boxes',[])
    ranks=sorted([(iou(owner,b[:4]),j) for j,b in enumerate(candidates) if box_valid(b[:4],w,h)],reverse=True)
    if not ranks or ranks[0][0]<.35:return {},None,'姿态工具没有匹配到可靠主体'
    if len(ranks)>1 and ranks[0][0]-ranks[1][0]<.1:return {},None,'姿态候选主体匹配存在歧义'
    index=ranks[0][1];points=prediction['keypoints'][index];scores=prediction['scores'][index];kp={}
    for j,name in enumerate(JOINTS,5):
        x,y=points[j][:2];inside=0<=x<=w and 0<=y<=h and owner[0]<=x<=owner[2] and owner[1]<=y<=owner[3]
        kp[name]=[round(x,2),round(y,2)] if scores[j]>=.5 and inside else None
    return kp,index,None

def main():
    p=argparse.ArgumentParser();p.add_argument('--pose',required=True);p.add_argument('--grounding',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out)
    if out.exists():raise ValueError('packet exists')
    rows=read_blind('data/pilot_v1/blind_packet.jsonl');poses={r['sample_id']:r for r in read_jsonl(a.pose)};grounding={r['sample_id']:r for r in read_jsonl(a.grounding)}
    visual=Path('data/annotations/assisted_pilot_v1/visual_review.tsv');decisions={int(x.split('|')[0]):x.split('|') for x in visual.read_text().splitlines()}
    overrides_path=visual.with_name('visual_overrides.json');overrides=json.loads(overrides_path.read_text())
    packet_id='assisted_v1_'+hashlib.sha256((sha256(visual)+sha256(overrides_path)+sha256(a.pose)+sha256(a.grounding)).encode()).hexdigest()[:16];timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    results=[]
    for i,base in enumerate(rows,1):
        _,identity,tb,ob,td,od,note=decisions[i];r=copy.deepcopy(base);w,h=r['image_width'],r['image_height']
        def box(s):return [round(v*(w if j%2==0 else h),2) for j,v in enumerate(map(float,s.split(',')))]
        target,owner=box(tb),box(ob)
        if not box_valid(target,w,h) or not box_valid(owner,w,h):raise ValueError(f'invalid visual box {i}')
        pred=poses.get(r['sample_id'],{'status':'unavailable'});gd=grounding.get(r['sample_id'],{'status':'unavailable'});flags=[note] if note else []
        kp,matched,issue=match_pose(owner,pred,w,h) if pred.get('status')=='ok' else ({},None,'姿态工具未返回可用结果')
        if issue:flags.append(issue)
        if gd.get('status')!='ok':flags.append('文本定位工具不可用，目标框来自助手视觉候选')
        elif not gd.get('boxes'):flags.append('文本定位无候选，目标框来自助手视觉候选')
        override=overrides.get(str(i),{})
        for k in override.get('clear_keypoints',[]):kp[k]=None
        if override.get('clear_target'):target=None
        if override.get('note'):flags.append(override['note'])
        target_kind='hand' if 'hand' in r['question'].lower() else 'arm' if 'arm' in r['question'].lower() else 'foot' if any(x in r['question'].lower() for x in ['foot','feet']) else 'leg'
        gd_candidates=[(iou(target,b[:4]),b[:4]) for b,label in zip(gd.get('boxes',[]),gd.get('labels',[])) if target is not None and target_kind in str(label) and box_valid(b[:4],w,h)]
        gd_best=max(gd_candidates,key=lambda x:x[0]) if gd_candidates else None
        if gd_best and gd_best[0]<.3:flags.append('文本定位框与视觉目标框差异较大，需人工核对')
        if identity=='unknown':flags.append('身体侧别待你确认')
        upper=i<=40 or 81<=i<=100;anchor=['left_shoulder','right_shoulder'] if upper else ['left_hip','right_hip']
        if any(kp.get(k) is None for k in anchor):flags.append('缺少可靠双侧锚点，暂不生成有效问题对')
        if i==95:target=None;kp={};flags.append('水下手部不可见，已清空推测框及关节')
        r.update(protocol=PROTOCOL,packet_id=packet_id,original_index=i,target_box=target,owner_box=owner,keypoints={k:kp.get(k) for k in JOINTS},identity=identity,
            answerable=False if target is None else None if identity=='unknown' else True,visibility='occluded' if target is None else 'partial' if '遮挡' in note else 'uncertain' if identity=='unknown' else 'visible',
            target_description=td,owner_description=od,notes=note,status='pending',annotator_id='',evidence_verified=False,human_review=None,review_history=[],pair_verified=False,anchor_keys=anchor,
            difficulty_tags=(['occlusion'] if '遮挡' in note else [])+(['multi_subject'] if '多人' in note or '交叠' in note else [])+(['small'] if '小' in note else []),
            pair_questions={'body':f'{od}的{td}属于其自身的左侧还是右侧？','screen':f'{od}的{td}中心位于该人物双'+('肩' if upper else '髋')+'中点的画面左侧还是画面右侧？'})
        if target is None:r['identity']='unknown'
        r['machine']={'origin':'tools_and_assistant_visual_review','reviewer_kind':'machine','visual_reviewed_at':timestamp,'review_basis':'all original images and all pose/target overlay contact sheets inspected by assistant; selected ambiguous images enlarged; candidate boxes are assistant estimates, pose points are tool predictions with recorded removals',
            'visual_review_sha256':sha256(visual),'visual_overrides_sha256':sha256(overrides_path),'visual_override':override,'pose_run':str(Path(a.pose).parent),'pose_status':pred.get('status'),'pose_instance':matched,'pose_error':pred.get('error'),
            'grounding_run':str(Path(a.grounding).parent),'grounding_status':gd.get('status'),'grounding_error':gd.get('error'),'grounding_boxes':gd.get('boxes',[]),'grounding_labels':gd.get('labels',[]),'grounding_best_target':gd_best,'pose_predictions_sha256':sha256(a.pose),'grounding_predictions_sha256':sha256(a.grounding),'flags':flags,'independent_human_evidence':False,
            'initial_fields':{k:copy.deepcopy(r[k]) for k in ['target_box','owner_box','keypoints','identity','visibility','answerable','target_description','owner_description']}}
        results.append(r)
    results.sort(key=lambda r:(not bool(r['machine']['flags']),r['original_index']))
    write_jsonl(out,results)
    write_json(str(out)+'.summary.json',{'packet_id':packet_id,'total':len(results),'pose_matched':sum(r['machine']['pose_instance'] is not None for r in results),'side_proposed':sum(r['identity']!='unknown' for r in results),'human_reviewed':0,'pair_anchor_candidates':sum(all(r['keypoints'].get(k) for k in r['anchor_keys']) for r in results),'independent_evidence':False})
    print(out)
if __name__=='__main__':main()
