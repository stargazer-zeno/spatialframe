"""Rebuild selected S0 releases and verify exact sealed public and private bytes.

Usage: python scripts/v4_restore_s0.py DATA_ROOT BLINK CV-Bench [3DSRBench COMFORT]
Input: verified raw Hub files in DATA_ROOT/raw. Output: image store, public_inputs
and sealed_gold in DATA_ROOT. Does not read scores or run models.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from hashlib import sha256
import json
import os
from pathlib import Path

from v4_s3_population import PINS, checked


def verify(root, name, pins):
    streams = []
    for folder in ('public_inputs', 'sealed_gold'):
        key = folder + '/' + name + '.jsonl'
        data = checked(root / key, pins[key])
        ids = [json.loads(line)['id'] for line in data.splitlines()]
        print(key, len(ids), sha256(data).hexdigest(), flush=True)
        streams.append(ids)
    if streams[0] != streams[1] or len(set(streams[0])) != len(streams[0]):
        raise ValueError('unaligned or duplicate IDs')


def generate(s0, root, name, pins, scratch):
    """Verify the complete stage before publishing. Publish sealed lists last."""
    from v4_restore_mirrorqa import publish
    with TemporaryDirectory(dir=scratch or root) as tmp:
        staging = Path(tmp)
        s0.ASSETS = staging
        try:
            s0.build(name)
            verify(staging, name, pins)
            def copy(path):
                data = path.read_bytes()
                if sha256(data).hexdigest() != path.stem:
                    raise ValueError('image hash mismatch')
                publish(root / path.relative_to(staging), data)
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(copy, (staging / 'images').glob('*/*')))
            for folder in ('public_inputs', 'sealed_gold'):
                key = folder + '/' + name + '.jsonl'
                publish(root / key, checked(staging / key, pins[key]))
        finally:
            s0.ASSETS = root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('names', nargs='+', choices=['3DSRBench', 'BLINK', 'CV-Bench', 'COMFORT'])
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--scratch', type=Path, help='temporary space for derivable images only')
    args = parser.parse_args()
    import v3_s0_setup as s0
    os.umask(0o077)
    root = args.data_root.resolve(strict=True)
    seal = s0.ROOT / 'reports/v3_s0_readiness/seal.json'
    pins = json.loads(checked(seal, PINS['seal.json']))['manifests']
    s0.ASSETS, s0.RAW = root, root / 'raw'
    for name in args.names:
        if not args.check_only:
            generate(s0, root, name, pins, args.scratch)
        verify(root, name, pins)


if __name__ == '__main__':
    main()
