"""Construct a P5 public input release and separate private gold from real human returns.

Usage: paper_p5_release.py RUN A.json B.json provenance.csv decisions.jsonl spotchecks.jsonl DEST.
Run by the independent custodian. Inputs are versioned blind submissions, source/event
verification, disputed-answer adjudications and group QC. Fails closed on missing data.
Does not run models, open predictions or score the final set.
"""
import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from mirrorframe.annotation_sampling import disposition
from mirrorframe.io import sha256
from paper_p5_packet import anon, compare
from paper_p5_sources import load, rows, store


def unique(rows_, get_key):
    found={}
    for row in rows_:
        k=get_key(row)
        if k in found:
            raise ValueError('duplicate human record')
        found[k]=row
    return found


def choice_for(frame, votes, resolution, allowed):
    values=[votes[k]['choice'] for k in ('A','B')]
    if values[0]==values[1] and values[0]!='uncertain' and resolution is None:
        return values[0]
    if resolution is None or not all(str(resolution.get(k,'')).strip() for k in ('reviewer','basis')):
        raise ValueError(f'{frame} requires real adjudication')
    v=resolution.get('choice')
    if v!='exclude' and v not in allowed:
        raise ValueError('invalid adjudicated answer')
    return v


def paired_choices(key, draft, independent, decisions):
    """Keep a photograph only when both same-target reference frames are answerable."""
    choices = {}
    for frame, options in [('body', draft['options']), ('screen', ['Left', 'Right'])]:
        value = choice_for(frame, independent[frame], decisions.get((key, frame)), options)
        if value == 'exclude':
            return {}, frame
        choices[frame] = (value, options)
    return choices, None


def release(run, a, b, source_file, answers_file, checks_file, dest):
    if dest.exists():
        raise FileExistsError(dest)
    packet=run/'review_packets'
    seal=load(packet/'seal.json')
    frozen=load(run/'source_freeze.json')
    if sha256(run/'method_freeze.json')!=frozen['upstream_model_protocol'] or sha256(run/'history.json')!=frozen['history']:
        raise ValueError('methods or historical inventory changed')
    known_groups=set(load(run/'history.json')['prior_groups'])
    if sha256(run/'frozen_drafts.json')!=seal['drafts'] or sha256(packet/'spotcheck_plan.json')!=seal['spotcheck']:
        raise ValueError('draft or QC plan changed')
    assigned={r['key']:r for r in load(run/'frozen_drafts.json')}
    with source_file.open(encoding='utf-8-sig',newline='') as f:
        provenance=unique(csv.DictReader(f),lambda r:r['key'])
    if set(provenance)!=set(assigned):
        raise ValueError('incomplete provenance review')
    template_path=packet/'provenance_review.csv'
    if sha256(template_path)!=seal['provenance_form']:
        raise ValueError('frozen source form changed')
    with template_path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if any(provenance[row['key']].get(k)!=v for k,v in row.items() if v and k!='status'):
                raise ValueError('frozen provenance fields changed')
    decisions=unique(rows(answers_file),lambda r:(r['key'],r['frame']))
    if any(k not in assigned or frame not in ('body','screen') for k,frame in decisions):
        raise ValueError('unknown adjudication')
    checks=unique(rows(checks_file),lambda r:r['key'])
    group_qc=disposition(load(packet/'spotcheck_plan.json'),checks)
    if not all(r['group_passed'] for r in group_qc):
        raise ValueError('required spotcheck or expanded group not resolved')
    expected_prov={r['key']:r for r in load(packet/'provenance.json')}
    if sha256(packet/'provenance.json')!=seal['provenance']:
        raise ValueError('source evidence changed')
    tmp_parent=dest.parent
    tmp_parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp:
        stage=Path(tmp)/'release'
        comparison=stage/'custodian'/'human_comparison.json'
        compare(run,(a,b),comparison)
        verified=load(comparison)['cases']
        pub={'body':[],'screen':[]}
        gold={'body':[],'screen':[]}
        excluded=[]
        for case in verified:
            k=case['key'];d=assigned[k];src=provenance[k];ref=expected_prov[k]
            if any(src[x]!=str(ref[x]) for x in ('provider','page','capture_date')) or src['proposed_group']!=ref['group']:
                raise ValueError('provenance identity differs from packet')
            if not src['reviewer'].strip() or not src['basis'].strip():
                raise ValueError('source checks need real reviewer and basis')
            if src['status']=='exclude':
                excluded.append(dict(key=k,reason='source excluded',basis=src['basis']))
                continue
            if (src['status']!='verified' or src['history_overlap'].strip().lower()!='no' or
                    not src['reviewed_event_or_series'].strip() or not src['verified_source_group'].strip() or
                    src['verified_source_group'].strip() in known_groups):
                raise ValueError('source or event still unverified')
            image=run/d['image']
            if sha256(image)!=d['sha256']:
                raise ValueError('final photograph changed')
            pair, rejected_frame = paired_choices(k, d['draft'], case['independent'], decisions)
            if rejected_frame:
                excluded.append(dict(key=k,frame=rejected_frame,reason='human judged same-target pair unanswerable'))
                continue
            for frame,(label,options) in pair.items():
                uid=anon(seal['drafts']+'|'+k+'|'+frame)
                pub[frame].append(dict(id=uid,image=str(image.resolve()),image_sha256=d['sha256'],
                    question=d['draft'][frame+'_question'],options=[chr(65+i)+'. '+s for i,s in enumerate(options)]))
                gold[frame].append(dict(id=uid,pair_id=anon(k+'|pair'),family=d['family'],source_group=src['verified_source_group'],
                                        answer='ABCD'[options.index(label)],label_origin='independent_human'))
        if not 300<=len(pub['body'])<=500:
            raise ValueError(f"final requires 300–500 accepted body questions; currently {len(pub['body'])}")
        files={}
        private={}
        for frame in pub:
            for bundle,records,basedir,refs in [('inputs',pub[frame],'public',files),('gold',gold[frame],'custodian',private)]:
                name=frame+'_'+bundle+'.jsonl'
                path=stage/basedir/name
                path.parent.mkdir(exist_ok=True)
                path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
                refs[name]=sha256(path)
        store(stage/'custodian'/'audit.json',dict(answers=private,excluded=excluded,assessments=[sha256(p) for p in (a,b,source_file,answers_file,checks_file)],
              evidence='two independent human forms, adjudication and real group QC'))
        store(stage/'public'/'seal.json',dict(inputs=files,body=len(pub['body']),screen=len(pub['screen']),
            method_freeze=sha256(run/'method_freeze.json'),approved_by_custodian_protocol=True,
            families=dict(Counter(r['family'] for r in gold['body']))))
        stage.rename(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run','a','b','provenance','decisions','spotchecks','destination'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    release(args.run,args.a,args.b,args.provenance,args.decisions,args.spotchecks,args.destination)
