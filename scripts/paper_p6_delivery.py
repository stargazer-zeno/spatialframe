"""Verify and package P6 after the final full unittest suite has completed.

Usage: RUN P5_REPORT P6_REPORT [FULL_TEST_LOG]. Bind the sealed component studies and actual
uncached measurements to the exported tables, records and final test transcript.
For question-level recovery also partition all physical HTTP attempts independently.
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


def execution_trace(run):
    """Preserve restart identities and available out-of-process samples with the portable report."""
    state=run/'question_resume_v1'
    attempts=[]
    for registration in sorted((state/'attempts').glob('*/start.json')):
        start=load(registration)
        job=start['job']
        log=state/'telemetry'/(job+'.jsonl')
        status=Path('/root/nas/experiments/gpuq')/job/'worker-status.json'
        entry=dict(start=start,start_sha256=sha256(registration),queue_status=load(status) if status.exists() else None)
        if log.exists():
            with log.open() as stream:
                entry['samples']=[json.loads(line) for line in stream if line.endswith('\n')]
            entry['samples_sha256']=sha256(log)
        attempts.append(entry)
    return dict(attempts=attempts,source=str(state))


def verify_segmented_costs(run, report, metrics):
    """Independently follow source directories, checking row provenance and disjoint HTTP billing."""
    amendment=load(report/'protocol_amendment.json')
    segment_root=run/'question_resume_v1'
    if sha256(report/'protocol_amendment.json')!=sha256(segment_root/'amendment.json'):
        raise ValueError('published amendment differs from preregistered supplement')
    ids=load(run/'profile_ids.json')
    arms=load(run/'protocol.json')['p6c']['arms']
    retained={}
    bound_http={}
    for seed in load(run/'protocol.json')['seeds']:
        seal,=(run/'live'/str(seed)).glob('*/seal.json')
        signed=load(seal)
        folder=seal.parent
        if sha256(folder/'binding.json')!=signed['binding']:
            raise ValueError('changed seed binding')
        if seed!=amendment['seed']:
            if sha256(seal)!=amendment['original_seals'][str(seed)]:
                raise ValueError('original continuous seed changed')
            retained[folder]=set(ids)
            continue
        binding=load(folder/'binding.json')
        if (binding.get('mode')!='segmented' or binding['amendment']!=sha256(report/'protocol_amendment.json')
                or sha256(report/'segments.json')!=signed['segments'] or signed['segments']!=binding['segments']):
            raise ValueError('segment map was not bound to the amendment')
        parts=load(report/'segments.json')
        if (parts[0]['source'],parts[0]['questions'],parts[0]['rows'],parts[0]['binding'])!=(
                amendment['prefix'],amendment['prefix_count'],amendment['prefix_rows_file'],amendment['prefix_binding']):
            raise ValueError('historical source differs from frozen 78-question prefix')
        prefix_manifest=segment_root/'prefix_receipts.json'
        if sha256(prefix_manifest)!=amendment['prefix_receipts'] or load(prefix_manifest)!=parts[0]['http_sha256']:
            raise ValueError('historical HTTP source changed')
        cursor=0
        physically_measured=[]
        for part in parts:
            raw=run/part['source']
            if (raw in retained or part['first_index']!=cursor or sha256(raw/'binding.json')!=part['binding']
                    or sha256(raw/'measurements.jsonl')!=part['rows']):
                raise ValueError('overlapping or changed physical source')
            completion=raw/'segment_complete.json'
            if completion.exists() and load(completion)!={'rows':part['rows'],'binding':part['binding']}:
                raise ValueError('physical completion record disagrees with segment fingerprints')
            selected=ids[cursor:cursor+part['questions']]
            with (raw/'measurements.jsonl').open() as stream:
                for i,key in enumerate(selected,cursor):
                    for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
                        row=json.loads(next(stream))
                        if (row['id'],row['arm'])!=(key,arm):
                            raise ValueError('accepted row differs from original rotation')
                        physically_measured.append(row)
            cursor+=len(selected)
            retained[raw]=set(selected)
            bound_http[raw]=dict(part['http_sha256'])
        with (folder/'measurements.jsonl').open() as stream:
            if cursor!=len(ids) or physically_measured!=[json.loads(line) for line in stream]:
                raise ValueError('segmented seal differs from physical trials')
    keys=('attempts','usage_receipts','prompt_tokens','completion_tokens')
    official={arm:Counter(dict.fromkeys(keys,0)) for arm in arms}
    extra_by_source={}
    physical=Counter(dict.fromkeys(keys,0))
    sources=[p for p in (run/'live').glob('*/*') if p.is_dir() and p.name!='question_resume_v1']
    sources.extend((segment_root/'attempts').glob('*/raw'))
    for raw in sources:
        extra=Counter(dict.fromkeys(keys,0))
        for path in raw.rglob('*_attempts/*.json'):
            rel=path.relative_to(raw)
            arm,key=rel.parts[:2]
            accepted=key in retained.get(raw,())
            if accepted and raw in bound_http and bound_http[raw].pop(str(rel),None)!=sha256(path):
                raise ValueError('accepted HTTP receipt fingerprint mismatch')
            target=official[arm] if accepted else extra
            usage=(load(path).get('raw') or {}).get('usage')
            amounts=dict(attempts=1,usage_receipts=int(bool(usage)),
                         prompt_tokens=(usage or {}).get('prompt_tokens',0),
                         completion_tokens=(usage or {}).get('completion_tokens',0))
            target.update(amounts)
            physical.update(amounts)
        if extra['attempts']:
            root=run/'live' if raw.is_relative_to(run/'live') else run
            extra_by_source[str(raw.relative_to(root))]=extra
    if any(bound_http.values()):
        raise ValueError('missing HTTP receipts')
    for arm,values in official.items():
        totals=metrics['systems']['arms'][arm]['totals']
        if any(values[key]!=totals[key] for key in keys):
            raise ValueError('official costs disagree with physical attempts')
    published=metrics['excluded_system_attempts']
    if set(extra_by_source)!={k for k,v in published.items() if v['attempts']}:
        raise ValueError('discarded source set mismatch')
    for source,values in extra_by_source.items():
        if any(published[source][k]!=values[k] for k in keys):
            raise ValueError('discarded costs disagree with physical attempts')
    return dict(official_by_arm=official,discarded_by_source=extra_by_source,all_recorded_attempts=physical,
                source_rows_verified=len(physically_measured),amendment=sha256(report/'protocol_amendment.json'),
                segments=sha256(report/'segments.json'))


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


def verify(run, p5, report, test_log=None):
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
    log=test_log or run/'delivery_unittest.log'
    tests=test_counts(log.read_text())
    shutil.copyfile(log,report/'unittest.log')
    names=('README.md','audit.json','protocol.json','metrics.json','questions.jsonl.gz','independent_recount.json','unittest.log')
    if any(v.get('timing_mode')=='segmented' for v in metrics['systems_by_seed'].values()):
        bind_file(report/'systems_cost_recount.json',verify_segmented_costs(run,report,metrics))
        bind_file(report/'resume_execution.json',execution_trace(run))
        names+=('protocol_amendment.json','segments.json','systems_cost_recount.json','resume_execution.json')
    manifest=dict(files={k:sha256(report/k) for k in names},seeds=seeds,profile_measurements=len(expected),
                  source_run=str(run),tests=tests,p5_delivery=sha256(p5/'manifest.json'))
    bind_file(report/'manifest.json',manifest)
    bind_file(run/'seal.json',dict(manifest=sha256(report/'manifest.json'),protocol=sha256(run/'protocol.json'),
              source_freeze=sha256(run/'source_freeze.json'),validator=sha256(Path(__file__)),
              mechanisms=sha256(run/'mechanism_recount.json'),live_bindings=metrics['systems']['bindings']))
    print(json.dumps(dict(report=str(report),manifest=sha256(report/'manifest.json'),tests=tests,counts=counts)))


if __name__=='__main__':
    verify(*(Path(arg).resolve() for arg in sys.argv[1:]))
