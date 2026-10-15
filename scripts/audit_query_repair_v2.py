"""Compare versioned queries on 640 frozen train inputs, then join frozen review.

Usage: conda run -n spatialframe python scripts/audit_query_repair_v2.py --out DIR
Reads question-only train inputs for adaptation, separately joins historic outcomes
AFTER checking the visual-review freeze. Writes CPU trace rows and descriptive
associations; never runs detection, inference, or modifies accepted annotations.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import socket
from datetime import datetime, timezone
from mirrorframe.query_repair_v2 import adapt

ROOT=Path('artifacts/query_repair_v2')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def build(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'train_changes.jsonl').exists():raise FileExistsError('refuse to replace prior audit')
    train=Path('artifacts/trajectory_sft_v1/train_inputs.json')
    old_manifest=read('artifacts/query_opportunity_audit_v1/manifest.json')
    assert digest(train)==old_manifest['inputs'][str(train)]
    rows=read(train);assert len(rows)==640 and len({r['sample_id'] for r in rows})==640
    changes=[]
    for row in rows:
        trace=adapt(row['question'])  # Only question crosses the adapter boundary.
        old=trace['original'];new=trace['queries']
        categories=[]
        if trace['status']=='unavailable':categories.append('explicit_unavailable')
        if new:
            for key in ('owner_query','target_query','anchor_family','direction'):
                if new[key]!=old.get(key):categories.append(key+'_changed')
        if not categories:categories=['unchanged']
        changes.append(dict(sample_id=row['sample_id'],question=row['question'],image_sha256=row['image_sha256'],categories=categories,**trace))
    with (out/'train_changes.jsonl').open('w') as f:
        for r in changes:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    summary=dict(total=640,sources=len({r['image_sha256'] for r in rows}),status=dict(Counter(r['status'] for r in changes)),categories=dict(Counter(c for r in changes for c in r['categories'])),reasons=dict(Counter(reason.split(':')[0] for r in changes for reason in r['reasons'])),new_inference=False,interpretation='query coverage, not localization accuracy or answer improvement')
    write(out/'train_summary.json',summary)
    frozen=read(ROOT/'first_pass_freeze.json');assert digest(ROOT/'first_pass.json')==frozen['sha256']
    review=read(ROOT/'first_pass.json')
    historic={r['sample_id']:r for r in lines('artifacts/query_opportunity_audit_v1/queries.jsonl')}
    tools={r['sample_id']:r for r in lines('artifacts/trajectory_sft_v1/tools_verified/tools.jsonl')}
    joined=[]
    for r in review:
        h=historic[r['sample_id']];tool=tools[r['sample_id']];tags=[]
        if r['query_semantics'] in ('lost','wrong'):tags.append('query_conversion_error')
        if r['query_semantics']=='preserved' and (r['target']=='wrong' or r['subject']=='wrong' or r['tool_status']!='ok'):tags.append('query_preserved_detection_or_selection_failure')
        if r['target']=='correct' and r['subject']=='correct' and r['geometry']=='plausible' and not h['ST_correct']:tags.append('plausible_geometry_downstream_error')
        if 'uncertain' in (r['clarity'],r['target'],r['subject'],r['geometry']) or r['tool_status']!='ok':tags.append('uncertain')
        joined.append(dict(review_id=r['review_id'],sample_id=r['sample_id'],tags=tags,historical_outcome=h['outcome'],C0_correct=h['C0_correct'],ST_correct=h['ST_correct'],actual_backend_error=tool.get('error'),review_type='assistant_visual_review',human_review=None,evidence_verified=False))
    write(out/'associations.json',dict(first_pass_sha256=frozen['sha256'],rows=joined,tag_counts=dict(Counter(t for r in joined for t in r['tags'])),interpretation='overlapping descriptive associations; not causal attribution; historical assisted labels are not independent truth'))
    paths=[train,ROOT/'first_pass.json',ROOT/'first_pass_freeze.json',Path('src/mirrorframe/fixed_tools.py'),Path('src/mirrorframe/query_repair_v2.py'),Path(__file__),Path('artifacts/query_opportunity_audit_v1/queries.jsonl'),Path('artifacts/trajectory_sft_v1/tools_verified/tools.jsonl')]
    write(out/'cpu_manifest.json',dict(run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+socket.gethostname()+'_query_repair_cpu',host=socket.gethostname(),source_commit='3a3d2ab11988e10bc6cade9e96fe8143b96fe6d4',snapshot='new files identified by SHA256; not claiming base commit contains new adapter',inputs={str(p):digest(p) for p in paths},outputs={p.name:digest(p) for p in out.glob('*.json*') if p.name!='cpu_manifest.json'},new_inference=False))
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    build(parser.parse_args().out)
