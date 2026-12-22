"""Verify public 3DSR/HSSD CircularEval inputs. Usage: S3A_RUN NEW_OUT.

Audit original TSV hashes, base64 images, question text and every rotation
against the frozen input. Write answer-free permutations for offline scoring.
The scorer can independently read each official answer after prediction.
"""
import base64
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys

from v4_s3_assets import sha
from v4_s3_population import ASSETS, write
from v4_s3_replay import SCOPE_SHA, inputs
from mirrorframe.scene_queries_v4 import parse

TABLES = {
    '3DSRBench': ('3dsrbench_v1_vlmevalkit_circular.tsv',
                  '5e25853ab24d8410379773a881d5d15e5ee5d0b9ea6031902e08dbc9565ced77',11686),
    'HSSD': ('3dsrbench_synthetic_vlmevalkit_circular.tsv',
             '3411454ed58b383576189385b9f108685b1afd253b9fde88e03b2e95e75c73c2',3532)
}


def rows(dataset):
    name, digest, count = TABLES[dataset]
    path = ASSETS/'raw'/dataset/name
    if sha(path) != digest:
        raise ValueError('circular TSV drift')
    csv.field_size_limit(sys.maxsize)
    with path.open(newline='') as stream:
        for n,row in enumerate(csv.DictReader(stream,delimiter='\t'),1):
            qid = re.sub(r'-[123]$', '', row['qid'])
            uid = sha256(f"3DSRBench|{row['category']}|{dataset}/{qid}".encode()).hexdigest()
            yield uid, row
    if n != count:
        raise ValueError('rotation count')


def rotation(q, options):
    origin = q['options']
    if len(options) != len(origin) or set(options) != set(origin):
        raise ValueError('changed options')
    perm = [origin.index(s) for s in options]
    if any(j != (i+perm[0]) % len(origin) for i,j in enumerate(perm)):
        raise ValueError('non-cyclic permutation')
    return perm


def audit(scope,out):
    index, questions = (inputs(scope, name) for name in ('index.json','questions.json'))
    expected = {i for i,r in index.items() if r['dataset'] in TABLES}
    result = defaultdict(list)
    stats = Counter()
    for dataset in TABLES:
        for uid,row in rows(dataset):
            if uid not in expected or index[uid]['dataset'] != dataset:
                raise ValueError('row identity')
            q = questions[uid]
            rgb_hash = sha256(base64.b64decode(row['image'],validate=True)).hexdigest()
            if (rgb_hash != index[uid]['assets'][0]['image_sha256'] or row['question'] != q['question']):
                raise ValueError(f'payload changed {dataset} {uid}')
            options = [row[c] for c in 'ABCD' if row[c]]
            perm = rotation(q,options)
            if parse(q['question'],frozenset(q['options'])) != parse(row['question'],frozenset(options)):
                raise ValueError('order-dependent semantics')
            result[uid].append(perm)
            stats[dataset] += 1
    if set(result) != expected:
        raise ValueError('population')
    for uid,perms in result.items():
        if sorted(p[0] for p in perms) != list(range(len(questions[uid]['options']))):
            raise ValueError('incomplete rotations')
    out.mkdir(parents=True)
    digest = write(out/'permutations.json',result)
    print(stats, len(result), flush=True)
    print(write(out/'audit.json',dict(scope=SCOPE_SHA,tables=TABLES,permutations=digest,
                                    rows=stats,questions=len(result),code=sha(Path(__file__)))))


if __name__ == '__main__':
    audit(*map(Path,sys.argv[1:]))
