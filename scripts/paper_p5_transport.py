"""Retain a repeatedly unavailable P5 drafting or preannotation call as missing.

Usage: paper_p5_transport.py RUN. This offline recovery step accepts three actual
HTTP 404 receipts bound to the same prompt and photo. Raw attempts stay immutable
and are counted once. No response, human answer or token usage is invented.
"""
from collections import defaultdict
from pathlib import Path
import sys

from mirrorframe.io import sha256
from paper_p5_sources import load, stamp, store


def record_missing(folder):
    pending = defaultdict(list)
    for path in folder.glob('*.failure-*.json'):
        key = path.name.split('.failure-', 1)[0]
        if not (folder / (key + '.json')).exists():
            pending[key].append(path)
    resolved = []
    for key, paths in pending.items():
        if len(paths) < 3:
            continue
        records = [load(path) for path in sorted(paths)]
        binding = records[0]['binding']
        if any(record['binding'] != binding for record in records) or binding['phase'] != folder.name:
            raise ValueError('failure receipts are bound to different inputs')
        if not all(record['attempts'] and all(attempt.get('status') == 404 for attempt in record['attempts'])
                   for record in records):
            continue
        references = {path.name: sha256(path) for path in sorted(paths)}
        store(folder / (key + '.json'), dict(binding=binding, received=stamp(), status='transport_unresolved',
              attempts=[], failure_receipts=references, reason='same request repeatedly returned HTTP 404 without a model response'))
        resolved.append(key)
    return resolved


if __name__ == '__main__':
    base = Path(sys.argv[1]) / 'machine_private'
    for phase in ('author', 'body', 'screen'):
        missing = record_missing(base / phase)
        if missing:
            print(phase, len(missing), 'persistent unreturned request(s)')
