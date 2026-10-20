"""Serialize explicit combined visual decisions without inferring any judgment.

Usage: python scripts/annotation/record_visual_replacement_review.py < decisions.json.
Each input is [ordinal,status,identity,owner_norm,target_norm,kept_indices,
point_overrides,owner_description,target_description,notes]. Null owner explicitly
confirms the displayed proposal box. Uses the numbered review sheet's candidate;
all other retained points/labels/boxes must be provided by the visual reviewer.
Outputs append-only assistant records with actual sheet hashes, never acceptance.
"""
import hashlib
import json
from pathlib import Path
import sys
from mirrorframe.io import read_jsonl,sha256
from mirrorframe.visual_prep_batches import combined,batches,ROOT


def main():
    rows,_,raw=combined();predictions={r['sample_id']:r for r in raw}
    indices={}
    for b in batches():
        path=Path(b['packet']).parent/'inspection_index.json'
        if path.exists():indices.update({r['index']:r for r in json.loads(path.read_text())})
    first_path=ROOT/'assistant_review.jsonl';final_path=ROOT/'assistant_geometry_review.jsonl'
    seen={r['index'] for r in read_jsonl(first_path)}
    keys=[s+'_'+p for p in ('shoulder','elbow','wrist','hip','knee','ankle') for s in ('left','right')]
    firsts=[];finals=[]
    for i,status,identity,owner,target,keep,over,od,td,note in json.load(sys.stdin):
        if i in seen:raise ValueError('duplicate decision ordinal')
        r=rows[i-1];ix=indices[i]
        if ix['sample_id']!=r['sample_id']:raise ValueError('ordinal mismatch')
        pose=next((p for p in predictions[r['sample_id']].get('poses',[]) if p['person_candidate']==ix['proposal_candidate']),None)
        w,h=r['image_width'],r['image_height']
        if owner is None and pose:owner=[v/(w if j%2==0 else h) for j,v in enumerate(pose['box'])]
        def pix(box):return [v*(w if j%2==0 else h) for j,v in enumerate(box)] if box else None
        points={}
        for k,key in enumerate(keys):
            proposal=pose['keypoints'].get(key,{}) if pose else {}
            pos=proposal.get('position') if k in keep else None
            if str(k) in over:pos=[over[str(k)][0]*w,over[str(k)][1]*h]
            if k in keep and pos is None:raise ValueError('cannot confirm unavailable proposal point')
            points[key]=dict(position=pos,available=pos is not None,confidence=proposal.get('score'),origin='assistant_visual_correction' if str(k) in over else 'automatic_visually_confirmed' if pos is not None else 'unavailable_after_visual_review')
        first=dict(index=i,sample_id=r['sample_id'],sheet=ix['sheet'],owner_box_normalized=owner,target_box_normalized=target,
            identity=identity,owner_description=od,target_description=td,assistant_disposition='pass' if status=='verified' else 'exclude',notes=note,
            reviewer_kind='assistant_visual',review_mode='combined_original_and_numbered_geometry',human_review=None,group_approval=None,evidence_verified=False)
        final=dict(index=i,sample_id=r['sample_id'],status=status,identity=identity,owner_box=pix(owner),target_box=pix(target),keypoints=points,
            pose_candidate=ix['proposal_candidate'],notes=note,reviewer_kind='assistant_visual',review_sheet=ix['sheet'],review_sheet_sha256=sha256(ix['sheet']),
            first_pass_sha256=hashlib.sha256(json.dumps(first,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),human_review=None,group_approval=None,accepted=False,evidence_verified=False)
        if status=='verified' and (identity not in ('left','right') or owner is None or target is None):raise ValueError('incomplete verified decision')
        firsts.append(first);finals.append(final);seen.add(i)
    for path,records in ((first_path,firsts),(final_path,finals)):
        with path.open('a') as f:
            for r in records:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    print('Saved',len(finals),'explicit decisions')

if __name__=='__main__':main()
