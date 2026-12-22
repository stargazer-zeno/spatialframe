"""Prepare direct-answer SpatialReasoner jobs and validate public assets.

Usage: prepare S3A_RUN CIRCULAR SOURCE_ZIP NEW_OUTPUT, or verify MODEL_DIR
OUTPUT_JSON. The specialist alone receives explicitly ordered choices.
Read the reference system message as data and never import upstream code.
"""
from collections import Counter
import argparse
import ast
from hashlib import sha1,sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from v4_s3_assets import sha
from v4_s3_population import EXPECTED, checked, write
from v4_s3_replay import inputs,SCOPE_SHA
from v4_s3d_circular import TABLES

REV = 'adf1c0b7fa8de55f5b4bd5e6210095307f413a7a'
ARCHIVE = '12da6d3116e52f91ba23ae8140c214d15925d5322731fe1ccfe9b036967e8e77'
PIN = 'c715fd3e64ab6e66f4d7405a5baea70a490f9c518b20381a30da552bdbf8d944'
PINFILE = Path('reports/v4_s3d_fullscope/specialist_files.json')
PARAMS = dict(max_new_tokens=512,top_p=.001,top_k=1,temperature=.01,repetition_penalty=1.,use_cache=True)


def validate(root):
    pins = json.loads(checked(PINFILE,PIN))
    state = json.loads((root/'.spatialframe-download.json').read_bytes())
    if (state['status']!='complete' or state['resolved_revision']!=pins['revision'] or
            state['repo_id']!=pins['model'] or set(state['expected_files'])!=set(pins['files'])):
        raise ValueError('incomplete or wrong specialist')
    hashes = {r['name']:r['sha256'] for r in state['files']}
    if set(hashes)!=set(pins['files']):
        raise ValueError('incomplete receipt')
    for name,entry in pins['files'].items():
        path = root/name
        size = entry['size']
        digest = sha(path)
        object_id = digest if len(entry['digest'])==64 else sha1(f'blob {size}\0'.encode()+path.read_bytes()).hexdigest()
        if path.stat().st_size!=size or digest!=hashes[name] or object_id!=entry['digest']:
            raise ValueError('model mismatch '+name)
    from safetensors import safe_open
    index = json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
    actual = {}
    for shard in sorted(set(index.values())):
        if shard not in hashes or not shard.endswith('.safetensors'):
            raise ValueError('unknown shard')
        with safe_open(root/shard,framework='pt',device='cpu') as f:
            for key in f.keys():
                if key in actual:
                    raise ValueError('duplicate tensor')
                actual[key] = shard
    if index!=actual:
        raise ValueError('wrong tensor index')
    return dict(pin=PIN,repo=pins['model'],revision=pins['revision'],tensors=len(index),hashes=hashes)


def system_message(archive):
    checked(archive,ARCHIVE)
    with ZipFile(archive) as zipped:
        root = 'SpatialReasoner-'+REV+'/src/'
        module = ast.parse(zipped.read(root+'spatial_reasoner/prompt.py'))
        prompt, = [ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign)
                   and getattr(n.targets[0],'id',None)=='SYSTEM_PROMPT']
        script = ast.parse(zipped.read(root+'eval/infer.py'))
        kwargs, = [n.value for n in ast.walk(script) if isinstance(n,ast.Assign) and
                   getattr(n.targets[0],'id',None)=='generate_kwargs']
        if dict(use_cache=True,**{k.arg:ast.literal_eval(k.value) for k in kwargs.keywords})!=PARAMS:
            raise ValueError('generation arguments')
    return prompt


def rotations(n):
    return [list(range(j,n))+list(range(j)) for j in range(n)]


def prompt(question,options):
    labels = '\n'.join(f'{letter}. {s}' for letter,s in zip('ABCD',options))
    return f'Question: {question}\nOptions:\n{labels}\nPlease select the correct answer from the options above.'


def options(row,perm):
    names = [re.sub(r'^[A-D]\.\s*','',s).strip() for s in row['options']]
    if sorted(perm)!=list(range(len(names))) or len(names) not in (2,4) or len(set(names))!=len(names):
        raise ValueError('malformed MCQ')
    return [names[k] for k in perm]


def tasks(scope,circular):
    index,questions = (inputs(scope,k) for k in ('index.json','questions.json'))
    audit = json.loads((circular/'audit.json').read_bytes())
    if audit['scope']!=SCOPE_SHA or audit['tables']!=json.loads(json.dumps(TABLES)):
        raise ValueError('wrong rotation scope')
    perms = json.loads(checked(circular/'permutations.json',audit['permutations']))
    if set(perms)!={i for i,r in index.items() if r['dataset'] in TABLES}:
        raise ValueError('missing rotations')
    for uid,row in sorted(questions.items()):
        meta = index[uid]
        groups = rotations(len(row['options']))
        orders = perms.get(uid,groups)
        if sorted(orders)!=groups:
            raise ValueError('rotation coverage')
        for turn,perm in enumerate(orders):
            choices = options(row,perm)
            text = prompt(row['question'],choices)
            yield meta['dataset'],dict(uid=uid,turn=turn,perm=perm,
                text_sha=sha256(text.encode()).hexdigest(),rgb_files=[a['image_sha256'] for a in meta['assets']])


def prepare(scope,circular,archive,out):
    system = system_message(archive)
    out.mkdir(parents=True)
    jobs = {ds:[] for ds in EXPECTED}
    counts = Counter()
    for ds,item in tasks(scope,circular):
        jobs[ds].append(item)
        if item['turn']==0:
            counts[ds]+=1
    if counts!=EXPECTED:
        raise ValueError('incomplete scope')
    hashes = {ds:write(out/(ds+'.json'),data) for ds,data in jobs.items()}
    print(write(out/'plan.json',dict(scope=SCOPE_SHA,author_archive=ARCHIVE,script=sha(Path(__file__)),
          model=PIN,system=sha256(system.encode()).hexdigest(),generation=PARAMS,
          direct_ordered_choices=True,questions=counts,jobs={k:len(v) for k,v in jobs.items()},
          files=hashes,evidence_verified=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for cmd,fields in [('verify',('root','out')),('prepare',('scope','circular','archive','out'))]:
        p = sub.add_parser(cmd)
        for name in fields:
            p.add_argument(name,type=Path)
    args = parser.parse_args()
    if args.action=='prepare':
        prepare(args.scope,args.circular,args.archive,args.out)
    else:
        print(write(args.out,validate(args.root)))
