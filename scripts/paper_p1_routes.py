"""Rebuild every pre-call P1 route from public language and original-view forwards.

Usage: paper_p1_routes.py RUN. The pure decision function receives no file
identity, gold, split metadata, category labels, tool observations or tool answers.
The caller independently compares its outputs with historical request flags.
"""
from pathlib import Path
import re
import sys

from mirrorframe import native_gain_gate as gate
from native_chain_scores import SEEDS
from native_joint_evidence import anatomical_option,PAWS
from native_semantic_evidence import JOINTS,semantic_axes
from paper_p1_direct import save,digest
from paper_p1_evidence import read,joint

PART=re.compile(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle|eye|ear)\b',re.I)


def limb_part(question,option_count):
    match=PART.search(question)
    if option_count==2 and match and match[1].lower() in JOINTS:return match[1].lower()
    return None


def request(question,options,raw,policy):
    view=gate.rotations(raw)
    learned=(policy.pre is not None and policy.post is not None and view.pred>=0 and policy.pre.probability(view.features)>.5)
    limb=bool(limb_part(question,len(options))) and set(semantic_axes(options)[1])=={-1,1}
    paws=len(options)==4 and {anatomical_option(o) for o in options}==PAWS
    return bool(learned or limb or paws)


def main(run):
    root=run/'public_routes'
    for seed in SEEDS:
        policy=gate.Policy.from_dict(read(joint.OLD/str(seed)/'policy.json'))
        for split in ('dev','test'):
            p=run/'ablation_inputs'/str(seed)/(split+'.json')
            assert digest(p)==read(run/'ablation_inputs/seal.json')[str(p.relative_to(run))]
            out={}
            for item,ref in zip(read(run/(split+'.json')),read(p),strict=True):
                assert item['id']==ref['id']
                flag=request(item['question'],item['options'],[v['direct'] for v in ref['values']],policy)
                assert flag==ref['route'],item['id']
                out[item['id']]=flag
            save(root/str(seed)/(split+'.json'),out)
    save(root/'seal.json',{str(p.relative_to(run)):digest(p) for p in sorted(root.glob('*/*.json'))})


if __name__=='__main__':main(Path(sys.argv[1]))
