"""Collect public R2 candidates and binary scores. Usage: v2_r2_collect.py RUN SPLIT.

Inputs are R0-attested public question/image rows and local model weights. Each
fresh split writes measured observations and its own completeness digest.
"""
import argparse
import json
import re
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
PARTS = {'ear':'ear. horn. antler.', 'eye':'eye.', 'leg':'leg. paw. hoof.', 'foot':'foot. paw. hoof.'}


PART_WORDS = {
    'foot': 'paw paws hoof hoofs hooves claw claws foot feet',
    'leg': 'leg legs limb limbs foreleg forelegs hindleg hindlegs forelimb forelimbs hindlimb hindlimbs',
    'eye': 'eye eyes', 'ear': 'ear ears horn horns antler antlers',
    **{key: key+' '+key+'s' for key in ('hand','wrist','elbow','arm','shoulder','ankle','knee')},
}
PART_MAP = {word: part for part, words in PART_WORDS.items() for word in words.split()}


def target_part(row):
    question = row['question'].lower().replace('’', "'")
    # Limit the noun phrase to the interrogative, including possessives like
    # "which of the black bear's front hooves". Ignore subsequent predicates.
    interrogative = re.search(r"\bwhich\s+(?:of\s+(?:(?:the|its)\s+)?)?",question)
    if interrogative:
        head = question[interrogative.end():]
        noun = r"(?:(?:human|front|hind|rear|four|back)\s+)*([a-z]+)\b"
        for prefix in ('', r"(?:[\w-]+\s+){0,3}[\w-]+'s?\s+"):
            match = re.match(prefix+noun,head)
            if match and match[1] in PART_MAP:
                return PART_MAP[match[1]]
    return row['part'] or 'body part'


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
        elif part in ('eye','ear'):
            import numpy as np
            pts,conf = timed('pose',lambda:locator.pose(np.asarray(image)[:,:,::-1].copy(),bboxes=[box]))
            owner['raw_pose'] = dict(points=pts[0].tolist(),scores=conf[0].tolist())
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


def load_stack():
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
    return locator, animal, selector


def prefix(path, rows):
    """Validate completed records and discard only an unterminated final write."""
    if not path.exists():
        return 0
    with path.open('rb+') as stream:
        count = 0
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return count
            if not line.endswith(b'\n'):
                stream.truncate(start)
                return count
            rec = json.loads(line)
            if count >= len(rows) or any(rec[k] != rows[count][j] for k,j in
                    [('id','id'),('image_sha256','image_sha256'),('public_question','question')]):
                raise ValueError('Observation prefix mismatch')
            count += 1


def collect(run, split, limit=None, stack=None):
    import torch
    path = FROZEN/(split+'.json')
    checked(path,read(ROOT/'reports/paper_p0_readiness/P0_readiness.json')['splits'][split]['sha256'])
    items = read(path)
    rows = items[:limit]
    folder = run/split
    folder.mkdir(parents=True,exist_ok=True)
    bank = folder/'observations.jsonl'
    manifest = folder/'observations_manifest.json'
    if manifest.exists():
        meta = read(manifest)
        checked(bank,meta['sha256'])
        if meta['rows'] != len(rows):
            raise ValueError('Split size changed')
        return
    locator, animal, selector = stack or load_stack()
    count = prefix(bank, rows)
    with bank.open('a') as stream:
        for number,row in enumerate(rows[count:],count+1):
            start = perf_counter()
            checked(Path(row['image']),row['image_sha256'])
            with Image.open(row['image']) as source:
                image = source.convert('RGB')
            part = target_part(row)
            rec = geometry(locator,animal,image,row['category'],part)
            annotate_candidates(rec["candidates"], part, rec["owners"])
            kept = nms(rec['candidates'],*image.size,limit=8)
            crops = [view(image,rec['owners'][c['owner_index']]['box'],c['box']) for c in kept]
            tick = perf_counter()
            scores = selector.score(image,row['question'],crops)
            torch.cuda.synchronize()
            rec.update(part=part,candidates=kept,scores=scores,id=row['id'],public_question=row['question'],
                       image_sha256=row['image_sha256'],selector_seconds=perf_counter()-tick,
                       detection_seconds=sum(c['seconds'] for c in rec['calls'] if c['tool']!='pose'),
                       pose_seconds=sum(c['seconds'] for c in rec['calls'] if c['tool']=='pose'),
                       observation_seconds=perf_counter()-start,geometry_reused=False,
                       api_calls=0,format_errors=0,evidence_verified=False)
            stream.write(json.dumps(rec,allow_nan=False)+'\n')
            stream.flush()
            if number % 200 == 0:
                print(split, number, '/', len(rows), flush=True)
    save(folder/'observations_manifest.json',dict(rows=len(rows[:limit]),complete=len(rows)==len(items),
                                                sha256=sha(folder/'observations.jsonl')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('split',choices=('train','dev','test'))
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    collect(args.run,args.split,args.limit)
