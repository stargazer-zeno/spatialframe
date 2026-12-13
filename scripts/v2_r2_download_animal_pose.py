"""Install the pinned official AP-10K HRNet checkpoint and download manifest.

Usage: python scripts/v2_r2_download_animal_pose.py [--local-file FILE].
The optional cached download undergoes the same size and SHA-256 checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

URL = 'https://download.openmmlab.com/mmpose/animal/hrnet/hrnet_w32_ap10k_256x256-18aac840_20211029.pth'
SHA256 = '18aac840eee49f190e1443d93c6c23784920d2fd90813a42d35c918ec23a36e9'
SIZE = 114918975
ROOT = Path('/root/nas/model/ap10k_animal_pose')


def verify(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
        digest = h.hexdigest()
    if path.stat().st_size != SIZE or digest != SHA256:
        raise ValueError(f'Unexpected checkpoint {path}: {digest}')


def install(local):
    ROOT.mkdir(parents=True,exist_ok=True)
    out = ROOT/Path(URL).name
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)/out.name
            with (local.open('rb') if local else urlopen(URL,timeout=90)) as src, path.open('xb') as dst:
                shutil.copyfileobj(src,dst)
            verify(path)
            path.replace(out)
    else:
        verify(out)
    manifest = dict(url=URL,bytes=SIZE,sha256=SHA256,architecture='HRNet-W32',dataset='AP-10K')
    (ROOT/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-file',type=Path)
    install(parser.parse_args().local_file)
