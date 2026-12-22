"""Shared S3d validation routines used by both replay and scoring programs.

Hash stored inputs, code, protocol and output traces. Reject missing rows,
duplicates and unrecognized source modules before any evaluation.
"""
import json
from pathlib import Path

from v4_s3_assets import sha
from v4_s3_population import checked
from v4_s3_replay import SCOPE_SHA


def verify(directory, expected):
    seal = json.loads((directory/'seal.json').read_bytes())
    protocol = json.loads(checked(directory/'protocol.json',seal['protocol']))
    if protocol['scope'] != SCOPE_SHA or protocol.get('evidence_verified') is not False:
        raise ValueError('invalid provenance')
    if not protocol['code'] or set(seal['files']) != set(expected):
        raise ValueError('missing source or artifact')
    for name,digest in protocol['code'].items():
        if Path(name).name != name or not name.endswith('.py'):
            raise ValueError('unexpected source name')
        root = 'scripts' if name.startswith('v4_') else 'src/mirrorframe'
        checked(Path(root)/name,digest)
    for name,digest in seal['files'].items():
        if sha(directory/name) != digest:
            raise ValueError('trace drift: '+name)
    return dict(seal=seal,protocol=protocol,sha256=sha(directory/'seal.json'))


def records(path, expected, field='uid'):
    result = {}
    with path.open() as f:
        for row in map(json.loads,f):
            key = row[field]
            if key in result:
                raise ValueError('duplicate result')
            result[key] = row
    if set(result) != set(expected):
        raise ValueError('wrong ID set')
    return result
