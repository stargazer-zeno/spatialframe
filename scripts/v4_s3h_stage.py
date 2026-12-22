"""Prepare local SpatialReasoner files before submitting a same-node GPU job.

Usage: MODEL_ROOT NEW_RECEIPT [--tmpfs /dev/shm] [--keep]. Copy only the
pinned files to a private directory. Verify with the frozen S3d validator.
Default is a CPU-only timed check with automatic cleanup. With --keep, the
caller owns this temporary copy until the GPU job is terminal. No GPU APIs,
submissions, source writes or partial-model fallbacks are used here.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time

from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3d_specialist import PIN, PINFILE, validate


def available():
    fields = {line.split(':')[0]:line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()}
    free = int(fields['MemAvailable'])*1024
    group = Path('/sys/fs/cgroup')
    if (group/'memory.max').exists():
        limit = (group/'memory.max').read_text().strip()
        if limit!='max':
            free=min(free,int(limit)-int((group/'memory.current').read_text()))
    return free


def copy_files(root, dest, files):
    for name,info in files.items():
        source = root/name
        if (Path(name).name!=name or source.is_symlink() or not source.is_file()
                or source.stat().st_size!=info['size']):
            raise ValueError('unexpected model file')
        with source.open('rb') as src, (dest/name).open('xb') as dst:
            shutil.copyfileobj(src,dst,length=4<<20)


def stage(root, receipt, tmpfs, keep):
    if receipt.exists():
        raise FileExistsError(receipt)
    files = json.loads(checked(PINFILE,PIN))['files']
    record = '.spatialframe-download.json'
    files[record] = dict(size=(root/record).stat().st_size)
    total = sum(f['size'] for f in files.values())
    # Only the optional staging experiment uses this headroom check.
    if shutil.disk_usage(tmpfs).free<total+(1<<30) or available()<total*2:
        raise RuntimeError('insufficient scratch headroom; use unchanged NAS source for direct inference')
    start = time.perf_counter()
    folder = Path(tempfile.mkdtemp(prefix='spatialframe-s3h-',dir=tmpfs)).resolve()
    retain = False
    try:
        copy_files(root,folder,files)
        copied = time.perf_counter()
        manifest = validate(folder)
        end = time.perf_counter()
        digest=write(receipt,dict(host=socket.gethostname(),model=manifest,bytes=total,
               retained_path=str(folder) if keep else None,source=str(root.resolve()),
               files=len(files),copy_seconds=copied-start,validation_seconds=end-copied,
               script=sha(Path(__file__)),pid=os.getpid(),gpu_calls=0))
        retain = keep
        print(digest,folder if keep else 'temporary validation only')
    finally:
        if not retain:
            shutil.rmtree(folder)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('receipt',type=Path)
    cli.add_argument('--tmpfs',type=Path,default=Path('/dev/shm'))
    cli.add_argument('--keep',action='store_true')
    stage(**vars(cli.parse_args()))
