"""Audit provisional full-dataset input isolation and flag anatomical wording.

Usage: --preview DIR --inventory JSONL --isolation JSON --out NEW_DIR.
Produces source-based training eligibility and review flags, never accepts labels
or modifies questions. Actual image review and final tool execution remain required.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
from mirrorframe.io import read_jsonl,sha256
from mirrorframe.pipeline_full import atom,jsonl,now

FORBIDDEN={'answer','semantic_answer','gold','correct_option','body_identity','body_side','target_box','owner_box','anchor_points'}
ANATOMY=re.compile(r'左手|右手|左脚|右脚|左腿|右腿|左臂|右臂|\b(?:left|right) (?:hand|arm|foot|leg)\b',re.I)


def forbidden_paths(value,path=''):
    found=[]
    if isinstance(value,dict):
        for k,v in value.items():
            p=path+'.'+k if path else k
            if k in FORBIDDEN:found.append(p)
            found.extend(forbidden_paths(v,p))
    elif isinstance(value,list):
        for i,v in enumerate(value):found.extend(forbidden_paths(v,f'{path}[{i}]'))
    return found


def eligible(source,blocked):
    return source['split']=='train' and source.get('training_eligible',False) and source['id'] not in blocked


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('preview','inventory','isolation','out'):p.add_argument('--'+name,required=True)
    a=p.parse_args();out=Path(a.out);assert not out.exists()
    inventory=read_jsonl(a.inventory);byid={r['id']:r for r in inventory}
    inherited={x['input']['question_id']:r for r in inventory for x in r.get('reuse',[])}
    isolation=json.loads(Path(a.isolation).read_text());assert isolation['inventory_sha256']==sha256(a.inventory)
    blocked=set(isolation['training_exclusion_ids']);preview=Path(a.preview)
    rows=read_jsonl(preview/'inputs_provisional.jsonl');gold={r['question_id']:r for r in read_jsonl(preview/'supervision_provisional.jsonl')}
    flags=[];eligibility=[];violations=[];pairs=defaultdict(list)
    for row in rows:
        qid=row['question_id'];src=inherited.get(qid,byid.get(row.get('pair_id')));assert src is not None
        bad=forbidden_paths(row)
        if bad:violations.append(dict(question_id=qid,fields=bad))
        assert row['image_sha256']==src['image_sha256'],'image identity mismatch'
        eligibility.append(dict(question_id=qid,source_id=src['id'],source_split=src['split'],training_eligible=eligible(src,blocked),near_duplicate_excluded=src['id'] in blocked))
        pairs[src['id']].append(row)
        if row.get('frame')=='body':
            prefix=row['question'].split('属于其自身')[0]
            if ANATOMY.search(prefix):flags.append(dict(question_id=qid,source_id=src['id'],question=row['question'],reason='anatomical_side_in_description',interpretation='Review only: may describe a different body part, not proven answer leakage.',historically_reused=qid in inherited,evidence_verified=False))
        if row.get('category')=='animal':
            assert len(row['options']) in (2,4)
            assert gold[qid]['semantic_answer'] in row['option_mapping'].values()
            if row['question_origin']=='original':assert row['question']==src['question'] and row['options']==src['options']
    for sid,rs in pairs.items():
        if byid[sid]['category']=='human':assert len(rs)==2 and {r['frame'] for r in rs}=={'body','screen'},'incomplete human pair'
    assert not violations,violations[:3]
    out.mkdir(parents=True);jsonl(out/'anatomical_wording_review.jsonl',flags);jsonl(out/'training_eligibility_preview.jsonl',eligibility)
    atom(out/'audit.json',dict(status='candidate_input_checks_passed_not_final_acceptance',created=now(),questions=len(rows),source_images=len(pairs),forbidden_input_fields=0,anatomical_wording_flags=len(flags),training_eligibility=Counter('eligible' if r['training_eligible'] else 'excluded' for r in eligibility),source_sha256=sha256(__file__),bindings={str(p):sha256(p) for p in [Path(a.inventory),Path(a.isolation),preview/'inputs_provisional.jsonl',preview/'supervision_provisional.jsonl']},note='Eligibility must be enforced by future training loaders; flags require review, never automatic rewriting or acceptance.'))
    print(json.dumps(json.loads((out/'audit.json').read_text()),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
