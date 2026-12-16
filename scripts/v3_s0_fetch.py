"""Run python scripts/v3_s0_fetch.py [REPO ...] to pin model and dataset files on NAS.

Each snapshot receipt binds upstream revision, payload name and local SHA-256.
"""
import concurrent.futures
import hashlib
import json
import argparse
import subprocess
import time
from pathlib import Path

import requests

MODEL = Path('/root/nas/model')
RAW = Path('/root/nas/datasets/spatial_benchmarks_v3/v1/raw')
SOURCES = [
 ('models','apple/DepthPro-hf','de816c8ce7168afcb231f96d501d72b869d0beda',MODEL/'depth_pro',('config.json','preprocessor_config.json','model.safetensors')),
 ('models','facebook/dinov2-large','47b73eefe95e8d44ec3623f8890bd894b6ea2d6c',MODEL/'orient_anything/dinov2-large',('config.json','preprocessor_config.json','model.safetensors')),
 ('models','Viglong/Orient-Anything','ecfa089828d9fab521d47133bedbdbfdef151cd4',MODEL/'orient_anything',('ronormsigma1/dino_weight.pt',)),
 ('models','Qwen/Qwen2.5-VL-7B-Instruct','cc594898137f460bfe9f0759e9844b3ce807cfb5',MODEL/'Qwen2.5-VL-7B-Instruct',()),
 ('datasets','wufeim/3DSRBench_synthetic','d5f836714c0040dc6ff69b30ae7a9ab6008e632f',RAW/'HSSD',()),
 ('datasets','ccvl/3DSRBench','5c90e422b68d0484d50a3ff06b3096ea7d288026',RAW/'3DSRBench',()),
 ('datasets','sled-umich/COMFORT','b1e5bcc421cc3fd78186001a7881146712658534',RAW/'COMFORT',()),
 ('datasets','nyu-visionx/CV-Bench','bc284db50d036958861cb60cdd7b77612052ce0d',RAW/'CV-Bench',()),
 ('datasets','BLINK-Benchmark/BLINK','a3666eb249237ba3d5eca8db21176cc47967e040',RAW/'BLINK',tuple(s+'/val-00000-of-00001.parquet' for s in ('Multi-view_Reasoning','Spatial_Relation','Relative_Depth')))]

def download(url, part, size):
    """Retain every received byte across curl timeouts or proxy connection resets."""
    failures = 0
    while not part.exists() or part.stat().st_size < size:
        before = part.stat().st_size if part.exists() else 0
        result = subprocess.run(['curl','--fail','--silent','--show-error','--location',
                                 '--connect-timeout','20','--max-time','180','--speed-time','40',
                                 '--speed-limit','4096','--continue-at','-','--output',str(part),url])
        after = part.stat().st_size if part.exists() else 0
        failures = failures+1 if before==after else 0
        if failures>=4 or (after>size):
            raise OSError(f'download stalled or oversized {part}, curl={result.returncode}, bytes={after}')
        if result.returncode:
            time.sleep(2)


def fetch(source):
    kind, repo, rev, dest, keep = source
    api = f'https://huggingface.co/api/{kind}/{repo}/revision/{rev}'
    response = requests.get(api, params={'blobs':'true'}, timeout=45)
    response.raise_for_status()
    info = response.json()
    if info['sha'] != rev:
        raise ValueError(f'unexpected revision for {repo}')
    entries = {item['rfilename']:item for item in info['siblings']}
    names = keep or tuple(entries)
    files = {}
    for name in names:
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError(f'unsafe source name {name}')
        obj = entries[name]
        path = dest/name
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = 'datasets/' if kind=='datasets' else ''
        url = f'https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}?download=true'
        src = path
        if not path.exists():
            src = path.with_suffix(path.suffix+'.part')
            download(url,src,obj['size'])
        sha = hashlib.sha256()
        git = hashlib.sha1(f'blob {src.stat().st_size}\0'.encode())
        with src.open('rb') as stream:
            for chunk in iter(lambda:stream.read(4<<20),b''):
                sha.update(chunk)
                if not obj.get('lfs'):
                    git.update(chunk)
        if obj.get('lfs'):
            valid = sha.hexdigest()==obj['lfs']['sha256']
        else:
            valid = git.hexdigest()==obj['blobId']
        if not valid or src.stat().st_size!=obj['size']:
            raise ValueError(f'upstream checksum mismatch: {src}')
        if src!=path:
            src.rename(path)
        files[name] = sha.hexdigest()
        print(repo,name,flush=True)
    receipt = dest/'symguard_snapshot.json'
    data = json.dumps(dict(repo=repo,revision=rev,files=files),indent=2)+'\n'
    if receipt.exists():
        if json.loads(receipt.read_text())!=json.loads(data):
            raise ValueError(f'snapshot identity changed: {receipt}')
    else:
        tmp = receipt.with_suffix('.tmp')
        tmp.write_text(data)
        tmp.replace(receipt)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repos',nargs='*',help='optional exact Hub repo IDs')
    args = parser.parse_args()
    sources = [s for s in SOURCES if not args.repos or s[1] in args.repos]
    if args.repos and set(args.repos)!={s[1] for s in sources}:
        parser.error('unknown repository')
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(fetch,s):s[1] for s in sources}
        failed = []
        for job in concurrent.futures.as_completed(jobs):
            try:
                job.result()
            except Exception as exc:
                failed.append(jobs[job])
                print(jobs[job],repr(exc),flush=True)
        if failed:
            raise SystemExit(f'failed repositories: {failed}')
