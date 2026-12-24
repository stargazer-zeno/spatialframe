"""Bounded range downloads for pinned S0 and SymPL inputs, with verified resume.

Usage: python scripts/v4_restore_downloads.py DATA_ROOT MODEL_ROOT GROUP...
Groups: datasets, perception, sympl. Uses the original locks and receipt formats.
Never requests a floating branch, rewrites an existing input or loads a weight.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import v3_s0_fetch as s0
import v4_s3_assets as sympl

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 4 << 20


def block(url, start, end, size):
    headers = {'Accept-Encoding': 'identity'}
    length = end - start
    if length != size:
        headers['Range'] = f'bytes={start}-{end-1}'
    for attempt in range(6):
        try:
            with urlopen(Request(url, headers=headers), timeout=20) as response:
                if length != size:
                    expected = f'bytes {start}-{end-1}/{size}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('wrong HTTP range')
                started = time.monotonic()
                data = bytearray()
                # A socket timeout alone cannot bound a trickle of bytes.
                while len(data) < length:
                    chunk = response.read(min(128 << 10, length - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) < length and time.monotonic() - started > 32:
                        raise TimeoutError('slow range')
                if len(data) != length or response.read(1):
                    raise OSError('short read')
                return data
        except (OSError, EOFError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def transfer(url, part, size, workers):
    start = part.stat().st_size if part.exists() else 0
    if start > size:
        raise ValueError(f'oversize partial file {part}')
    if start == size:
        return
    # Ordered append keeps a contiguous prefix on interruption. The queue
    # bounds memory even when an earlier range stalls.
    part.parent.mkdir(parents=True, exist_ok=True)
    print('resume', part.name, start, size, flush=True)
    # Codeload ZIPs may not implement HTTP ranges. Verify one whole archive.
    if url.startswith('https://codeload.github.com/'):
        if size > 64 << 20:
            raise ValueError('unexpected source archive size')
        data = block(url, 0, size, size)
        if start and part.read_bytes() != data[:start]:
            raise ValueError(f'incompatible prefix, preserved {part}')
        with part.open('ab') as out:
            out.write(data[start:])
        return
    with part.open('ab') as out, ThreadPoolExecutor(workers) as pool:
        pending = deque()
        def append():
            out.write(pending.popleft().result())
            out.flush()
            if out.tell() % (128 << 20) < CHUNK:
                print(time.asctime(), part.name, out.tell(), size, flush=True)
        for pos in range(start, size, CHUNK):
            pending.append(pool.submit(block, url, pos, min(pos + CHUNK, size), size))
            if len(pending) >= 2 * workers:
                append()
        while pending:
            append()


def publish_verified(part, path, valid):
    if path.exists():
        raise FileExistsError(path)
    if not valid:
        bad = part.with_name(part.name + '.bad-' + str(time.time_ns()))
        part.rename(bad)
        raise ValueError(f'checksum mismatch, preserved {bad}')
    part.rename(path)


def s0_group(data, models, group, workers):
    sources = [s for s in s0.SOURCES if s[0] == group and not s[1].startswith('Qwen/')]
    lock = json.loads((ROOT / 'reports/v3_s0_readiness/protocol.json').read_bytes())
    from v4_s3_population import checked, PINS
    receipt_pins = json.loads(checked(ROOT / 'reports/v3_s0_readiness/readiness.json',
                                      PINS['readiness.json']))['snapshots']
    # Prioritize the two paired public TSVs and the synthetic parquet.
    order = ['3dsrbench_synthetic_vlmevalkit.tsv', '3dsrbench_v1_vlmevalkit.tsv',
             'data/test-00000-of-00001.parquet']
    tasks, receipts = [], []
    for kind, repo, rev, old, keep in sources:
        dest = (data / 'raw' / old.name if kind == 'datasets' else
                models / repo.split('/')[-1] / 'versions' / rev)
        if lock['source_revisions'][repo] != rev:
            raise ValueError('revision changed')
        entries = lock['expected_hub_objects'][repo]
        prefix = 'datasets/' if kind == 'datasets' else ''
        # Match the actual sealed order, including BLINK, whose fetcher's
        # default subset lists two otherwise identical entries in reverse.
        ordered = tuple(entries) if kind == 'datasets' else tuple(keep or entries)
        if set(ordered) != set(keep or entries) or set(ordered) != set(receipt_pins[repo]['files']):
            raise ValueError('release membership changed')
        receipts.append((kind, repo, rev, dest, ordered))
        for name in keep or entries:
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError('unsafe name')
            url = f'https://huggingface.co/{prefix}{repo}/resolve/{rev}/{quote(name)}?download=true'
            tasks.append((name, url, dest / name, entries[name]))
    for name, url, path, entry in sorted(tasks, key=lambda t: (
            order.index(t[0]) if t[0] in order else len(order), t[3]['size'])):
        if not path.exists():
            part = path.with_suffix(path.suffix + '.part')
            transfer(url, part, entry['size'], workers)
            if part.stat().st_size != entry['size']:
                raise ValueError('incorrect length')
            if entry.get('lfs'):
                ok = sympl.sha(part) == entry['lfs']['sha256']
            else:
                git = hashlib.sha1(f"blob {entry['size']}\0".encode())
                git.update(part.read_bytes())
                ok = git.hexdigest() == entry['blobId']
            publish_verified(part, path, ok)
            print('verified', name, flush=True)
    for source in receipts:
        s0.fetch(source)
        checked(source[3] / 'symguard_snapshot.json', receipt_pins[source[1]]['sha256'])


def sympl_group(models, workers):
    lock = json.loads((ROOT / 'reports/v4_s3_sympl/assets.json').read_bytes())
    dest = models / 'SymPL/versions' / sympl.SOURCES['SymPL'][1]
    for name, spec in lock.items():
        path = dest / name
        if path.exists():
            continue
        part = path.with_suffix(path.suffix + '.part')
        transfer(spec['url'], part, spec['size'], workers)
        publish_verified(part, path, sympl.sha(part) == spec['sha256'])
        print('verified', name, flush=True)
    if sympl.verify(dest, False) != lock:
        raise ValueError('SymPL asset mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('models', type=Path)
    parser.add_argument('groups', nargs='+', choices=['datasets', 'perception', 'sympl'])
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    os.umask(0o077)
    print(time.asctime(), os.getpid(), args, flush=True)
    for group in args.groups:
        if group == 'sympl':
            sympl_group(args.models, args.workers)
        else:
            kind = 'models' if group == 'perception' else 'datasets'
            s0_group(args.data, args.models, kind, args.workers)
        print('PASS', group, time.asctime(), flush=True)


if __name__ == '__main__':
    main()
