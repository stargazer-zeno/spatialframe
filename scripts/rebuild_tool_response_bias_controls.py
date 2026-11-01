"""Rebuild missing deterministic control PNGs from frozen input bindings.

Usage: PYTHONPATH=src python scripts/rebuild_tool_response_bias_controls.py.
Reads originals and bindings on NAS; preserves existing files, requires their
SHA to match, generates missing controls and verifies the frozen output SHA.
"""
from pathlib import Path
from PIL import Image
from mirrorframe.tool_response_bias_v1 import ART
from mirrorframe.io import read_jsonl,sha256

def main():
    items={r['question_id']:r for name in ('selection.jsonl','smoke.jsonl') for r in read_jsonl(ART/name)}
    count=0
    for r in read_jsonl(ART/'bindings.jsonl'):
        c=r['control']
        if not c:continue
        item=items[r['question_id']];path=Path(c['path'])
        if sha256(item['image'])!=item['image_sha256']:raise ValueError('original changed')
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(item['image']) as image:image.convert('RGB').resize(tuple(c['size']),Image.Resampling.LANCZOS).save(path)
        if sha256(path)!=c['sha256']:raise ValueError('control changed')
        count+=1
    print('verified controls',count)

if __name__=='__main__':main()
