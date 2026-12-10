"""Verify and package P6 after the final full unittest suite has completed.

Usage: RUN P5_REPORT P6_REPORT. Bind the sealed component studies and actual
uncached measurements to the exported tables, records and final test transcript.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import shutil
import sys
from mirrorframe.io import sha256
from paper_p5_sources import load,store


def bind_file(path, value):
    if not path.exists():
        store(path,value)
    elif load(path)!=value:
        raise ValueError('different sealed content: '+str(path))


def test_counts(text):
    summary=re.search(r'^Ran (\d+) tests? in [\d.]+s\s+OK(?: \(skipped=(\d+)\))?\s*\Z',text,re.M)
    if not summary:
        raise ValueError('final full unittest summary unavailable or unsuccessful')
    total=int(summary[1])
    skipped=int(summary[2] or 0)
    return dict(total=total,passed=total-skipped,failed=0,skipped=skipped)


def verify(run, p5, report):
    protocol=load(run/'protocol.json')
    seeds=protocol['seeds']
    arms=protocol['p6c']['arms']
    if sha256(report/'protocol.json')!=sha256(run/'protocol.json'):
        raise ValueError('published protocol mismatch')
    p5manifest=load(p5/'manifest.json')
    for name,digest in p5manifest['files'].items():
        if sha256(p5/name)!=digest:
            raise ValueError('P5 delivery changed: '+name)
    files=dict(frames=run/'frames.json',interventions=run/'intervene/metrics.json',systems=run/'live/metrics.json')
    metrics=load(report/'metrics.json')
    for k,path in files.items():
        if load(path)!=metrics[k]:
            raise ValueError('component results mismatch: '+k)
    if metrics['frames']['p5_questions']!=sha256(p5/'questions.jsonl.gz'):
        raise ValueError('P6a uses a different P5 export')
    reference=load(run/'mechanism_recount.json')
    if reference['frames_sha']!=sha256(files['frames']) or reference['interventions_sha']!=sha256(files['interventions']):
        raise ValueError('mechanism recount binding mismatch')
    for condition,values in reference['relative_effects_vanilla'].items():
        new=metrics['agent_minus_overlay_change'][condition]['vanilla']
        if any(abs(x-y)>1e-9 for x,y in zip([new['delta_pp'],*new['ci95_pp']],[values['delta_pp'],*values['ci95_pp']],strict=True)):
            raise ValueError('intervention contrast disagrees with independent calculation')
    ids=load(run/'profile_ids.json')
    if len(ids)!=len(set(ids)) or sha256(run/'profile_ids.json')!=protocol['sample']:
        raise ValueError('profile sample changed')
    expected={(s,k,a) for s in seeds for k in ids for a in arms}
    receipts={}
    for s in seeds:
        seal,=(run/'live'/str(s)).glob('*/seal.json')
        if sha256(seal)!=metrics['systems']['bindings'][str(s)]:
            raise ValueError('live seed mismatch')
        data=seal.parent/'measurements.jsonl'
        if sha256(data)!=load(seal)['rows']:
            raise ValueError('changed timing rows')
        with data.open() as stream:
            for line in stream:
                row=json.loads(line)
                key=s,row['id'],row['arm']
                if key in receipts:
                    raise ValueError('duplicate timed trial')
                receipts[key]=row
    if set(receipts)!=expected:
        raise ValueError('incomplete uncached trial coverage')
    counts=Counter()
    with gzip.open(report/'questions.jsonl.gz','rt') as stream:
        for line in stream:
            record=json.loads(line)
            stage=record.pop('stage')
            counts[stage]+=1
            if stage=='live':
                key=record.pop('seed'),record['id'],record['arm']
                record.pop('gold')
                if record!=receipts.pop(key):
                    raise ValueError('exported live trial mismatch')
    if receipts or counts!=dict(frames=2*312*3*2*3,intervene=556*len(seeds),live=len(expected)):
        raise ValueError('export coverage mismatch')
    audit=load(report/'independent_recount.json')
    if audit['questions']!=sha256(report/'questions.jsonl.gz') or audit['physical_measurements']!=len(expected):
        raise ValueError('independent recount incomplete')
    log=run/'delivery_unittest.log'
    tests=test_counts(log.read_text())
    shutil.copyfile(log,report/'unittest.log')
    names=('README.md','audit.json','protocol.json','metrics.json','questions.jsonl.gz','independent_recount.json','unittest.log')
    manifest=dict(files={k:sha256(report/k) for k in names},seeds=seeds,profile_measurements=len(expected),
                  source_run=str(run),tests=tests,p5_delivery=sha256(p5/'manifest.json'))
    bind_file(report/'manifest.json',manifest)
    bind_file(run/'seal.json',dict(manifest=sha256(report/'manifest.json'),protocol=sha256(run/'protocol.json'),
              source_freeze=sha256(run/'source_freeze.json'),validator=sha256(Path(__file__)),
              mechanisms=sha256(run/'mechanism_recount.json'),live_bindings=metrics['systems']['bindings']))
    print(json.dumps(dict(report=str(report),manifest=sha256(report/'manifest.json'),tests=tests,counts=counts)))


if __name__=='__main__':
    verify(*(Path(arg).resolve() for arg in sys.argv[1:]))
