"""Prepare and ingest sequential replacement batches without rewriting frozen inputs.

Usage: python -m mirrorframe.visual_prep_batches prepare | ingest --run PATH.
Reads the original frozen queue and actual review summary. Writes immutable
batch packets and raw copies, plus a compact batch index for the review compiler.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from PIL import Image
from .io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from .annotation_sampling import make_plan

ROOT=Path('data/annotations/visual_assistance_prep_v1')
ART=Path('artifacts/visual_assistance_prep_v1')
INDEX=ROOT/'replacement_batches.json'


def batches():
    return json.loads(INDEX.read_text()) if INDEX.exists() else []


def combined():
    rows=read_jsonl(ROOT/'blind_packet.jsonl')
    selection=read_jsonl(ROOT/'selection.jsonl')
    raw=read_jsonl(ART/'preannotation_predictions.jsonl')
    for b in batches():
        if b['status']!='preannotated':continue
        for key in ('packet','selection','raw'):
            if sha256(b[key])!=b[key+'_sha256']:raise ValueError('changed batch '+key)
        rows+=read_jsonl(b['packet']);selection+=read_jsonl(b['selection']);raw+=read_jsonl(b['raw'])
    for values in (rows,selection,raw):
        if len({r['sample_id'] for r in values})!=len(values):raise ValueError('duplicate batch ID')
    if {r['sample_id'] for r in rows}!={r['sample_id'] for r in raw}:raise ValueError('incomplete raw')
    return rows,selection,raw


def next_rows(queue, processed, counts):
    used={r['sample_id'] for r in processed};chosen=[]
    for split,quota in [('train',160),('internal_eval',50)]:
        for part in ('human_upper_limb','human_lower_limb'):
            deficit=max(0,quota-counts.get(split+'/'+part,0))
            pool=[r for r in queue if r['destination']==split and r['part']==part and r['sample_id'] not in used]
            chosen+=pool[:deficit]
    return chosen


def prepare():
    index=batches()
    if any(b['status']!='preannotated' for b in index):raise ValueError('existing unfinished replacement batch')
    rows,selected,_=combined()
    summary=json.loads((ROOT/'review_summary.json').read_text())
    if summary.get('assistant_geometry_reviewed')!=len(rows):raise ValueError('finish all current visual review first')
    chosen=next_rows(read_jsonl(ROOT/'queue.jsonl'),selected,summary['valid_pending_strata'])
    if not chosen:print('No remaining candidates or quotas fulfilled');return
    out=ROOT/'replacements'/f'{len(index)+1:03d}';out.mkdir(parents=True,exist_ok=False)
    source={r['image']:r for r in read_jsonl('data/mirrorqa_dedup_v1/vqa_files/all.jsonl')}
    packet=[]
    for r in chosen:
        path=safe_image(Path('data/mirrorqa_dedup_v1/images'),r['image'])
        if sha256(path)!=r['sha256']:raise ValueError('changed candidate pixels')
        with Image.open(path) as im:
            im.load()
            if im.size!=(r['width'],r['height']):raise ValueError('changed dimensions')
        packet.append(dict(schema_version='1.0',sample_id=r['sample_id'],image=r['image'],question=source[r['image']]['question'],image_width=r['width'],image_height=r['height']))
    write_jsonl(out/'blind_packet.jsonl',packet);write_jsonl(out/'selection.jsonl',chosen)
    entry=dict(status='prepared',ordinal_start=len(rows)+1,rows=len(packet),packet=str(out/'blind_packet.jsonl'),selection=str(out/'selection.jsonl'),
        summary_sha256=sha256(ROOT/'review_summary.json'),queue_sha256=sha256(ROOT/'queue.jsonl'),strata=dict(Counter(r['destination']+'/'+r['part'] for r in chosen)),evidence_verified=False)
    for key in ('packet','selection'):entry[key+'_sha256']=sha256(entry[key])
    write_json(out/'preparation.json',entry);index.append(entry);write_json(INDEX,index)
    print(json.dumps(entry,ensure_ascii=False,indent=2))


def ingest(run):
    index=batches();entry=index[-1]
    if entry['status']!='prepared':raise ValueError('no prepared batch')
    run=Path(run);status=json.loads((run/'status.json').read_text());identity=json.loads((run/'run.json').read_text())
    if status['status']!='complete' or status['records']!=entry['rows']:raise ValueError('incomplete preannotation')
    if identity['packet_sha256']!=entry['packet_sha256']:raise ValueError('wrong run packet')
    raw=run/'predictions.jsonl'
    if sha256(raw)!=status['predictions_sha256']:raise ValueError('raw mismatch')
    if {r['sample_id'] for r in read_jsonl(raw)}!={r['sample_id'] for r in read_jsonl(entry['packet'])}:raise ValueError('raw ID mismatch')
    out=Path(entry['packet']).parent/'preannotation_predictions.jsonl'
    with out.open('xb') as f:f.write(raw.read_bytes())
    entry.update(status='preannotated',run=str(run),raw=str(out),raw_sha256=sha256(out),identity=identity)
    write_json(INDEX,index)
    rows,_,_=combined();write_json(ROOT/'processed_spotcheck_plan.json',make_plan([r['sample_id'] for r in rows]))
    print('Ingested',entry['rows'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','ingest']);p.add_argument('--run');a=p.parse_args()
    prepare() if a.action=='prepare' else ingest(a.run)
