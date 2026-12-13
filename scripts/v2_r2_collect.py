"""Collect public R2 candidates and binary scores. Usage: v2_r2_collect.py RUN SPLIT.

Inputs are R0-attested public question/image rows and local model weights. Each
fresh split writes measured observations and its own completeness digest.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
from mirrorframe.animal_pose_local import AnimalPose, LIMBS, annotate_candidates
from mirrorframe.local_selector_v2 import Selector, view
from mirrorframe.tool_recovery_v5 import CandidateLocator, JOINTS, nms
from v2_r0_setup import read, checked, save, sha

ROOT = Path("/root/nas/spatialframe_tasks/ag-agent-v2")
FROZEN = ROOT.parent / "native-joint-evidence-v1/artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91"

MODELS = Path('/root/nas/model')
ANIMALS = 'animal. dog. cat. horse. cow. sheep. bear. elephant. zebra. giraffe. lion. tiger. deer. bird. monkey. panda. fox. rabbit. leopard. camel. goat.'
PARTS = {'ear':'ear.', 'eye':'eye.', 'leg':'leg. paw. hoof.', 'foot':'foot. paw. hoof.'}


def pose_parts(points, owner, part, size):
    groups = {'left_eye':(0,), 'right_eye':(1,)} if part=='eye' else LIMBS
    if part not in ('eye','foot','leg','hand'):
        return []
    candidates = []
    pad = max(3, .035*max(owner[2]-owner[0], owner[3]-owner[1]))
    for name, joints in groups.items():
        indices = joints[-1:] if part in ('hand','foot') else joints
        pts = [points[j] for j in indices]
        score = min(p[2] for p in pts)
        if score < .2:
            continue
        xs, ys, _ = zip(*pts)
        box = [max(0,min(xs)-pad), max(0,min(ys)-pad),
               min(size[0],max(xs)+pad), min(size[1],max(ys)+pad)]
        candidates.append(dict(box=box, score=score, origin='ap10k', anatomy=name, joints=indices))
    return candidates


def geometry(locator, animal, image, category, part):
    if category=='human' and part in JOINTS:
        family = 'hip' if part in ('leg','foot','ankle','knee') else 'shoulder'
        record = locator.candidates(image,part,family)
        if any(c['status']!='ok' for c in record['calls']):
            raise RuntimeError(record['calls'])
        return record
    query = ANIMALS if category=='animal' else 'person.'
    owners, candidates, calls = [], [], []
    def timed(name, fn):
        start = perf_counter()
        value = fn()
        calls.append(dict(tool=name, seconds=perf_counter()-start, status='ok'))
        return value
    for owner in nms(timed('detect_owner', lambda:locator.detect(image,query)), *image.size):
        box = owner['box']
        local = []
        if category=='animal':
            points = timed('pose', lambda:animal.landmarks(image,box))
            owner['landmarks'] = points
            local.extend(pose_parts(points,box,part,image.size))
        crop = tuple(round(v) for v in box)
        if crop[2]<=crop[0] or crop[3]<=crop[1]:
            continue
        targets = timed('detect_parts',lambda:locator.detect(image.crop(crop),PARTS.get(part,part+'.')))
        for t in targets:
            shifted = [v+crop[i%2] for i,v in enumerate(t['box'])]
            local.append(dict(**{k:v for k,v in t.items() if k!='box'},box=shifted,origin='dino_part'))
        candidates.extend(dict(**t,owner_index=len(owners)) for t in local)
        owners.append(owner)
    return dict(owners=owners,candidates=candidates,calls=calls,actual_tool=True,is_gold=False)


def collect(run, split, limit):
    import torch
    path = FROZEN/(split+'.json')
    checked(path,read(ROOT/'reports/paper_p0_readiness/P0_readiness.json')['splits'][split]['sha256'])
    rows = read(path)
    folder = run/split
    folder.mkdir(parents=True,exist_ok=False)
    manifest = read(MODELS/'rtmw_pose_manifest.json')
    onnx = MODELS/'rtmw_pose'/Path(manifest['path']).name
    checked(onnx,manifest['sha256'])
    ap = MODELS/'ap10k_animal_pose'
    meta = read(ap/'download_manifest.json')
    checkpoint = ap/Path(meta['url']).name
    checked(checkpoint,meta['sha256'])
    locator = CandidateLocator(str(MODELS/'grounding-dino-tiny-a2bb814d'),str(onnx),'cuda:0')
    animal = AnimalPose(checkpoint,'cuda:0')
    selector = Selector(MODELS/'Qwen3.5-9B')
    with (folder/'observations.jsonl').open('x') as stream:
        for row in rows[:limit]:
            start = perf_counter()
            checked(Path(row['image']),row['image_sha256'])
            with Image.open(row['image']) as source:
                image = source.convert('RGB')
            part = row['part'] or ('leg' if row['category']=='animal' else 'body part')
            rec = geometry(locator,animal,image,row['category'],part)
            annotate_candidates(rec["candidates"], part)
            kept = nms(rec['candidates'],*image.size,limit=8)
            crops = [view(image,rec['owners'][c['owner_index']]['box'],c['box']) for c in kept]
            tick = perf_counter()
            scores = selector.score(image,row['question'],crops)
            torch.cuda.synchronize()
            rec.update(candidates=kept,scores=scores,id=row['id'],public_question=row['question'],
                       image_sha256=row['image_sha256'],selector_seconds=perf_counter()-tick,
                       detection_seconds=sum(c['seconds'] for c in rec['calls'] if c['tool']!='pose'),
                       pose_seconds=sum(c['seconds'] for c in rec['calls'] if c['tool']=='pose'),
                       observation_seconds=perf_counter()-start,geometry_reused=False,
                       api_calls=0,format_errors=0,evidence_verified=False)
            stream.write(json.dumps(rec,allow_nan=False)+'\n')
            stream.flush()
    save(folder/'observations_manifest.json',dict(rows=len(rows[:limit]),complete=len(rows[:limit])==len(rows),
                                                sha256=sha(folder/'observations.jsonl')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('split',choices=('train','dev','test'))
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    collect(args.run,args.split,args.limit)
