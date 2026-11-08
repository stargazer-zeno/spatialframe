"""Render real proposal overlays and a review page without accepting any labels.

Usage: PYTHONPATH=src python scripts/annotation/render_pipeline_1k_proposals.py
--run PROPOSAL_RUN. Inputs raw VLM/pose proposals and original pixels; outputs
NAS overlays, review index and browser HTML with explicit pending status.
"""
import argparse
import html
import json
from pathlib import Path
from PIL import Image,ImageDraw
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256
from mirrorframe.pipeline_1k import ROOT


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True);a=ap.parse_args();run=Path(a.run)
    rows=read_jsonl(run/'proposals.jsonl');inputs={r['sample_id']:r for r in read_jsonl(ROOT/'blind_packet.jsonl')}
    out=run/'review';out.mkdir(exist_ok=True);cards=[];index=[]
    for r in rows:
        sid=r['sample_id'];original=(Path('data/mirrorqa_dedup_v1/images')/inputs[sid]['image']).resolve()
        if sha256(original)!=r['image_sha256']:raise ValueError('changed original')
        with Image.open(original) as im:
            im=im.convert('RGB');draw=ImageDraw.Draw(im)
            for key,color in [('owner_box','blue'),('target_box','orange')]:
                if key in r:draw.rectangle(r[key],outline=color,width=3)
            for name,point in r.get('keypoints',{}).items():
                if point is not None:
                    x,y=point;draw.ellipse((x-3,y-3,x+3,y+3),fill='lime');draw.text((x+3,y),name,fill='yellow',stroke_width=1,stroke_fill='black')
            view=out/(sid+'.jpg');im.save(view,quality=90)
        record=dict(sample_id=sid,original=str(original),view=str(view.resolve()),view_sha256=sha256(view),status=r['status'],proposal=r,accepted=False);index.append(record)
        text=html.escape(json.dumps(r,ensure_ascii=False,indent=2))
        cards.append('<article data-state="'+r['status']+'"><h3>'+sid+'</h3><p>'+html.escape(inputs[sid]['question'])+'</p><img loading="lazy" width="440" src="'+str(original)+'"><img loading="lazy" width="440" src="'+sid+'.jpg"><details><summary>机器候选，未审核／未接收</summary><pre>'+text+'</pre></details></article>')
    page='<!doctype html><meta charset="utf-8"><title>千图预标注审核</title><h1>机器候选，未接收；侧别和点位可能有误</h1><select id="filter"><option>all</option><option>pending_visual_review</option><option>unresolved</option></select>'+''.join(cards)+'<script>document.querySelector("select").onchange=e=>document.querySelectorAll("article").forEach(a=>a.hidden=e.target.value!=="all"&&a.dataset.state!==e.target.value)</script>'
    (out/'index.html').write_text(page);write_jsonl(out/'index.jsonl',index);write_json(out/'manifest.json',dict(records=len(rows),proposals_sha256=sha256(run/'proposals.jsonl'),index_sha256=sha256(out/'index.jsonl'),accepted=0,evidence_verified=False));print(out/'index.html')

if __name__=='__main__':main()
