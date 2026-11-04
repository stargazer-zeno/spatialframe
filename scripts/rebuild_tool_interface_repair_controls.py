#!/usr/bin/env python
"""Rebuild only missing repair control PNGs from frozen original-image bindings.

Usage: PYTHONPATH=src python scripts/rebuild_tool_interface_repair_controls.py.
Inputs: selection/smoke original pixels and recorded sizes/SHA. Outputs: exact
RGB/LANCZOS control PNGs; never changes protocol, existing files or predictions.
"""
from pathlib import Path
from PIL import Image
from mirrorframe.tool_interface_repair import ART
from mirrorframe.io import read_jsonl,sha256

def main():
    items={r['question_id']:r for name in ('selection.jsonl','smoke.jsonl') for r in read_jsonl(ART/name)}
    created=0
    for row in read_jsonl(ART/'bindings.jsonl'):
        control=row['control']
        if not control:continue
        path=Path(control['path']);item=items[row['question_id']]
        if not path.exists():
            if sha256(item['image'])!=item['image_sha256']:raise ValueError('original changed')
            path.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(item['image']) as image:image.convert('RGB').resize(tuple(control['size']),Image.Resampling.LANCZOS).save(path)
            created+=1
        if sha256(path)!=control['sha256']:raise ValueError('control differs; preserve and investigate')
    print('missing controls rebuilt:',created)

if __name__=='__main__':main()
