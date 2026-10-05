"""Render expansion inspection sheets and compile explicit assistant decisions.

Usage: python scripts/annotation/supervise_expansion.py sheets|packet --run RUN.
Reads frozen blind candidates and real predictions; sheets are generated views.
Packet compilation requires one explicit visual decision for every candidate,
checks both ordinal and sample identity, retains machine provenance and leaves
human confirmation pending for all records.
"""
import argparse
import copy
import json
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont
from mirrorframe.assisted import PROTOCOL
from mirrorframe.assisted_ui import build_ui
from mirrorframe.geometry import box_valid, iou
from mirrorframe.io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from mirrorframe.expansion import IMAGES

ROOT=Path('data/annotations/expansion_v1')
VIEWS=Path('artifacts/tool_views/expansion_v1')
JOINTS=['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']


def sheets(run):
    rows=read_jsonl(ROOT/'blind_packet.jsonl');pred={r['sample_id']:r for r in read_jsonl(Path(run)/'predictions.jsonl')}
    VIEWS.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    for start in range(0,len(rows),6):
        sheet=Image.new('RGB',(1600,1800),'white');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(rows[start:start+6]):
            x=(j%2)*800;y=(j//2)*600
            title=f'{start+j+1}. {r["question"]}'
            draw.multiline_text((x+6,y+4),'\n'.join(textwrap.wrap(title,76)),font=font,fill='black',spacing=4)
            im=Image.open(safe_image(IMAGES,r['image'])).convert('RGB');overlay=im.copy();d=ImageDraw.Draw(overlay);p=pred[r['sample_id']]
            for pose in p.get('poses',[]):
                b=pose['box'];d.rectangle(b,outline='blue',width=2);d.text((b[0]+2,b[1]+2),'P'+str(pose['person_candidate']),fill='blue',stroke_width=1,stroke_fill='white')
                for name,q in pose['keypoints'].items():
                    if q['position'] is not None:
                        xx,yy=q['position'];d.ellipse((xx-2,yy-2,xx+2,yy+2),fill='lime');d.text((xx+3,yy),name.replace('left_','L').replace('right_','R')[:4],fill='yellow',stroke_width=1,stroke_fill='black')
            for k,pic in enumerate([im,overlay]):
                pic.thumbnail((390,485));sheet.paste(pic,(x+5+k*400,y+85))
            draw.text((x+5,y+575),f'{r["image_width"]}x{r["image_height"]} | original / real pose candidates | {p["status"]}',font=small,fill='black')
        sheet.save(VIEWS/f'inspection_{start//6+1:03d}.jpg',quality=93)
    return dict(sheets=(len(rows)+5)//6,images=len(rows),views=str(VIEWS))


def packet(run,decisions_path):
    rows=read_jsonl(ROOT/'blind_packet.jsonl');selected={r['sample_id']:r for r in read_jsonl(ROOT/'selection.jsonl')}
    predictions={r['sample_id']:r for r in read_jsonl(Path(run)/'predictions.jsonl')}
    decisions=read_jsonl(decisions_path);indexed={r['index']:r for r in decisions}
    if len(indexed)!=len(decisions) or set(indexed)!=set(range(1,len(rows)+1)):raise ValueError('explicit unique visual decisions required for every row')
    out=ROOT/'packet.jsonl'
    if out.exists():raise FileExistsError(out)
    decisions_hash=sha256(decisions_path);predictions_hash=sha256(Path(run)/'predictions.jsonl')
    packet_id='expansion_v1_'+decisions_hash[:12]+'_'+predictions_hash[:12]
    result=[]
    for i,base in enumerate(rows,1):
        d=indexed[i];r=copy.deepcopy(base);w,h=r['image_width'],r['image_height'];p=predictions[r['sample_id']]
        if d.get('sample_id')!=r['sample_id']:raise ValueError(f'visual decision sample mismatch at {i}')
        def normalized_box(b):
            if b is None:return None
            values=[round(float(v)*(w if j%2==0 else h),2) for j,v in enumerate(b)]
            if not box_valid(values,w,h):raise ValueError(f'invalid visual box at {i}')
            return values
        owner=normalized_box(d['owner_box']);target=normalized_box(d['target_box']);poses=p.get('poses',[])
        if d.get('pose_candidate') is not None:
            matched=[x for x in poses if x['person_candidate']==d['pose_candidate']]
            if len(matched)!=1:raise ValueError(f'unknown inspected pose at {i}')
            pose=matched[0]
            if owner is None or iou(owner,pose['box'])<.25:raise ValueError(f'pose belongs to different owner at {i}')
        else:pose=None
        kp={k:(pose['keypoints'][k]['position'] if pose else None) for k in JOINTS}
        for name in d.get('clear_keypoints',[]):
            if name not in JOINTS:raise ValueError(f'unknown joint to clear at {i}: {name}')
            kp[name]=None
        identity=d['identity']
        if identity not in ('left','right','unknown'):raise ValueError('invalid assistant side')
        upper=selected[r['sample_id']]['part']=='human_upper_limb';anchors=['left_shoulder','right_shoulder'] if upper else ['left_hip','right_hip']
        flags=list(d.get('flags',[]));missing=any(kp[k] is None for k in anchors)
        if missing:flags.append('双侧锚点缺失，人工确认前不导出有效问题对')
        if identity=='unknown':flags.append('身体侧别待人工确认')
        od,td=d['owner_description'],d['target_description']
        r.update(protocol=PROTOCOL,packet_id=packet_id,original_index=i,target_box=target,owner_box=owner,keypoints=kp,
                 identity=identity,visibility=d['visibility'],answerable=False if target is None else None if identity=='unknown' else True,
                 target_description=td,owner_description=od,difficulty_tags=d.get('difficulty_tags',[]),notes=d.get('notes',''),
                 evidence_verified=False,human_review=None,review_history=[],pair_verified=False,anchor_keys=anchors,
                 pair_questions=dict(body=f'{od}的{td}属于其自身的左侧还是右侧？',screen=f'{od}的{td}中心位于该人物双'+('肩' if upper else '髋')+'中点的画面左侧还是画面右侧？'))
        r['machine']=dict(origin='real_tools_and_explicit_assistant_visual_review',reviewer_kind='machine',
            tool_run=str(run),predictions_sha256=predictions_hash,visual_review_sha256=decisions_hash,
            visual_decision=d,pose_candidate=d.get('pose_candidate'),flags=flags,independent_human_evidence=False,
            initial_fields={k:copy.deepcopy(r[k]) for k in ['target_box','owner_box','keypoints','identity','visibility','answerable','target_description','owner_description']})
        result.append(r)
    write_jsonl(out,result)
    summary=dict(packet_id=packet_id,total=len(result),human_reviewed=0,pending=len(result),
                 complete_anchor_candidates=sum(all(r['keypoints'][k] for k in r['anchor_keys']) for r in result),evidence_verified=False)
    write_json(ROOT/'packet_summary.json',summary)
    build_ui(out,IMAGES,Path('artifacts/annotation_expansion_v1'))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['sheets','packet']);parser.add_argument('--run',required=True);parser.add_argument('--decisions',default=str(ROOT/'visual_review.jsonl'));a=parser.parse_args()
    print(json.dumps(sheets(a.run) if a.action=='sheets' else packet(a.run,a.decisions),ensure_ascii=False,indent=2))
