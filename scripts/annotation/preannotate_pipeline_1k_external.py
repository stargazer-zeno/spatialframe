"""Adapt the existing real pose runner to a separate acquired-image directory.

Usage: PYTHONPATH=src python scripts/annotation/preannotate_pipeline_1k_external.py
 --image-root DIR --packet BLIND_JSONL --out NEW_RUN [--limit N]
Checks image hashes before loading. The frozen detector/pose runner remains
unchanged; outputs include its source snapshot and this explicit path adapter.
"""
import argparse
import importlib.util
from pathlib import Path
import sys

from mirrorframe.assisted import read_blind
from mirrorframe.io import safe_image,sha256,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image-root',required=True);p.add_argument('--packet',required=True)
    p.add_argument('--out',required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    images=Path(a.image_root).resolve();rows=read_blind(a.packet)
    if a.limit:rows=rows[:a.limit]
    for row in rows:
        if sha256(safe_image(images,row['image']))!=row['image_sha256']:
            raise ValueError('acquired image changed')
    runner=Path(__file__).with_name('preannotate_pipeline_1k.py')
    spec=importlib.util.spec_from_file_location('frozen_preannotation',runner)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.IMAGES=images
    sys.argv=[str(runner),'--packet',a.packet,'--out',a.out]+(['--limit',str(a.limit)] if a.limit else [])
    try:module.main()
    finally:
        out=Path(a.out)
        if out.exists():
            (out/'path_adapter.py').write_bytes(Path(__file__).read_bytes())
            write_json(out/'path_adapter.json',dict(image_root=str(images),packet=a.packet,
                packet_sha256=sha256(a.packet),adapter_sha256=sha256(__file__),runner_sha256=sha256(runner),
                checked_images=len(rows),original_runner_unmodified=True,evidence_verified=False))


if __name__=='__main__':main()
