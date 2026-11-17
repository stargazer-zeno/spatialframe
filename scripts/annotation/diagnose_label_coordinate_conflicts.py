"""Diagnose possible mixed coordinate units in unresolved historical annotations.

Usage: --run ORIGINAL_RUN --out NEW_JSON. Reads cached blind annotations only;
compares a strictly bounded pixel-to-normalized hypothesis to existing geometry.
Never rewrites labels or treats agreement as independent visual evidence.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import json
from mirrorframe.io import read_jsonl,sha256
from mirrorframe.pipeline_full import atom,now

spec=importlib.util.spec_from_file_location('repair',Path(__file__).with_name('repair_full_annotations.py'))
repair=importlib.util.module_from_spec(spec);spec.loader.exec_module(repair)


def diagnose(run,row):
    d=Path(run)/'items'/row['id'];ann=json.loads((d/'annotation.json').read_text())
    if ann['status']!='unresolved':return None
    vals=[];bindings={}
    for phase in ('label','verify','resolve'):
        p=d/(phase+'.json')
        if not p.exists():continue
        r=json.loads(p.read_text());bindings[str(p)]=sha256(p)
        if r['status']=='ok' and r['value']['status']=='ok':vals.append((phase,r['value']))
    matches=[]
    for pa,a in vals:
        try:changed=repair.label_pixels_to_normalized(dict(a,coordinate_space='pixel',image_size=[row['width'],row['height']]),row['width'],row['height'])
        except (AssertionError,KeyError,TypeError,ValueError):continue
        for pb,b in vals:
            if pa!=pb and not repair.pointset_compatible(a,b) and repair.pointset_compatible(changed,b):matches.append(dict(converted_stage=pa,unchanged_stage=pb))
    if not matches:return None
    return dict(id=row['id'],category=row['category'],width=row['width'],height=row['height'],matches=matches,source_bindings=bindings,accepted=False,evidence_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();assert not Path(a.out).exists()
    rows=read_jsonl(Path(a.run)/'packet.jsonl')
    with ThreadPoolExecutor(max_workers=12) as pool:results=[x for x in pool.map(lambda r:diagnose(a.run,r),rows) if x]
    atom(a.out,dict(created=now(),source_run=str(Path(a.run).resolve()),source_sha256=sha256(__file__),conversion_source_sha256=sha256(repair.__file__),records=results,candidate_count=len(results),accepted_labels=0,note='Hypothesis only: bounded conversion can explain cached geometry disagreement. Requires fresh blind pixel-coordinate verification; never auto-accept or infer that the answer is true.'))
    print('possible mixed-unit conflicts:',len(results),flush=True)


if __name__=='__main__':main()
