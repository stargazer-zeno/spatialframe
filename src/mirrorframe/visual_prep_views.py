"""Execute question-only automatic geometry once per frozen source and cache views.

Usage: python -m mirrorframe.visual_prep_views. Reads original blind questions
and pixels, never supervision or reviewed geometry. Existing hash-bound caches
are reused; new sources receive actual v3 calls and seven same-geometry views.
"""
from collections import Counter
import json
from pathlib import Path
import socket
import subprocess
import os
import time
from PIL import Image
from .io import read_jsonl, write_jsonl, write_json, sha256
from .visual_prep_batches import combined
from .visual_assistance import DenseLocator, render, VARIANTS
from .visual_prep_smoke import answer_prompt

ART=Path('artifacts/visual_assistance_prep_v1')
CACHE=Path('artifacts/tool_views/visual_assistance_prep_v1/automatic')


def main():
    rows,selection,_=combined();selected={r['sample_id']:r for r in selection}
    path=ART/'candidate_views.jsonl';old=read_jsonl(path) if path.exists() else [];by_id={r['sample_id']:r for r in old}
    missing=[r for r in rows if r['sample_id'] not in by_id]
    identity=dict(host=socket.gethostname(),pid=os.getpid(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        module_sha256=sha256(__file__),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),backend='CPU unchanged v3',
        input_policy='Original blind English question and image pixels only; no reviewed fields, IDs or labels passed to locator',evidence_verified=False)
    write_json(ART/'candidate_views_execution.json',dict(identity,status='running',new_sources=len(missing)))
    locator=None
    if missing:
        identity['gpu_before_cpu_load']=subprocess.check_output(['nvidia-smi'],text=True)
        mapping=json.loads((ART/'resource_map.json').read_text())
        import torch
        torch.set_num_threads(4)
        locator=DenseLocator(mapping['grounding'],mapping['pose']['path'])
    for i,r in enumerate(rows,1):
        sid=r['sample_id'];image_path=Path('data/mirrorqa_dedup_v1/images')/r['image']
        if sid in by_id:
            cached=by_id[sid]
            if cached['question']!=r['question'] or cached['image_sha256']!=selected[sid]['sha256']:raise ValueError('changed cached input')
            for v in cached['views'].values():
                if sha256(v['image'])!=v['image_sha256']:raise ValueError('changed cached pixels')
            continue
        if sha256(image_path)!=selected[sid]['sha256']:raise ValueError('changed new pixels')
        started=time.perf_counter()
        with Image.open(image_path) as image:
            im=image.convert('RGB');tool=locator(im,r['question'])
            views={v:render(im,tool,v,CACHE/sid/(v+'.png')) for v in VARIANTS}
        for v in views.values():v['prompt']=answer_prompt(r['question'],v['coordinates'])
        record=dict(sample_id=sid,question=r['question'],image_sha256=selected[sid]['sha256'],tool=tool,views=views,
            dispatch_seconds=time.perf_counter()-started,execution=identity,evidence_verified=False)
        old.append(record);by_id[sid]=record
        write_jsonl(path,old)
        write_json(ART/'candidate_views_execution.json',dict(identity,status='running',completed=len(old),total=len(rows)))
        print(i,len(rows),tool['status'],tool['failure_kind'],flush=True)
    summary=dict(identity,status='complete',sources=len(old),representations=sum(len(r['views']) for r in old),
        tool_status=dict(Counter(r['tool']['status'] for r in old)),failure_kinds=dict(Counter(r['tool']['failure_kind'] for r in old)),
        dense_coverage=dict(Counter(sum(p['available'] for p in r['tool']['dense_points']) for r in old)),records_sha256=sha256(path))
    write_json(ART/'candidate_views_execution.json',summary)

if __name__=='__main__':main()
