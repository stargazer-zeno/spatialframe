"""Build offline independent P5 annotation assignments and compare real returned forms.

Usage: paper_p5_packet.py RUN build, or RUN compare A.json B.json DEST.
The two blinded packets contain only pixels, one question at a time, choices and
separate attribution. Machine answers stay in the private run. Comparing human
forms creates an adjudication queue, never releases gold or launches evaluation.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from mirrorframe.annotation_sampling import make_plan
from mirrorframe.io import sha256
from paper_p5_sources import load, rank, store

FORM = Path(__file__).with_name('paper_p5_review_form.html')
ROLES = ('A','B')


def anon(seed):
    return hashlib.sha256(seed.encode()).hexdigest()[:24]


def csv_bytes(fields, records):
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore')
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode('utf-8-sig')


def assignment(drafts, role, seal):
    public=[]
    private={}
    for row in drafts:
        draft=row['draft']
        for frame,options in [('body',draft['options']),('screen',['Left','Right'])]:
            uid=anon('|'.join((seal,role,row['key'],frame)))
            public.append(dict(id=uid,image='images/'+Path(row['image']).name,frame=frame,
                               question=draft[frame+'_question'],options=options))
            private[uid]=[row['key'],frame]
    public.sort(key=lambda r:rank(role+r['id']))
    binding=hashlib.sha256(json.dumps(public,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return dict(role=role,binding=binding,items=public),private


def build(run):
    draft_seal=load(run/'draft_seal.json')
    if sha256(run/'frozen_drafts.json')!=draft_seal['sha256'] or not (run/'method_freeze.json').is_file():
        raise ValueError('draft or method freeze missing')
    drafts=load(run/'frozen_drafts.json')
    source={r['key']:r for r in load(run/'author_queue.json')}
    event_file=run/'event_hints.json'
    events={}
    if (run/'event_seal.json').exists():
        if sha256(event_file)!=load(run/'event_seal.json')['events']:
            raise ValueError('source-event evidence changed')
        events=load(event_file)
    dest=run/'review_packets'
    dest.mkdir(exist_ok=True)
    fields=['key','family','original_id','provider','page','artist','credit','license','license_url',
            'capture_date','group','original_url','image_url','received_sha256','sha256','retrieved','metadata_file']
    store(dest/'provenance.json',[{k:source[r['key']][k] for k in fields} for r in drafts])
    credit_rows=[]
    for row in drafts:
        s=source[row['key']]
        terms=s['license_url']
        if s['provider']=='iNaturalist':
            # iNaturalist's Shared::LicenseModule maps per-photo CC codes to 4.0 and CC0 to 1.0.
            terms={'cc0':'https://creativecommons.org/publicdomain/zero/1.0/',
                   'cc-by':'https://creativecommons.org/licenses/by/4.0/',
                   'cc-by-sa':'https://creativecommons.org/licenses/by-sa/4.0/'}[s['license']]
        credit_rows.append(dict(file=Path(row['image']).name,title=s['title'],creator=s['artist'],
                           credit=s['credit'],license=s['license'],license_record=s['license_url'],
                           license_terms=terms,source=s['page'],changes=s['derivative']))
    attribution=csv_bytes(list(credit_rows[0]),credit_rows)
    (dest/'attribution.csv').write_bytes(attribution)
    # These are review aids for the provenance custodian, not annotations or accepted source groups.
    steward=[]
    for row in drafts:
        s=source[row['key']]
        event=events.get(row['key'],{})
        steward.append(dict(key=row['key'],provider=s['provider'],page=s['page'],original_id=s['original_id'],
            capture_date=s['capture_date'],title=s['title'],image_file=Path(row['image']).name,
            credited_creator=s['artist'],observation_or_event_page=s.get('observation_page',s['page']),
            observation_id=s.get('observation_id',''),event_category_hints=json.dumps(event.get('hints',[]),ensure_ascii=False),
            prior_event_candidates=json.dumps(event.get('prior_event_candidates',{}),ensure_ascii=False),
            proposed_group=s['group'],reviewed_event_or_series='',verified_source_group='',history_overlap='',
            reviewer='',basis='',status='pending'))
    (dest/'provenance_review.csv').write_bytes(csv_bytes(list(steward[0]),steward))
    template=FORM.read_text()
    if template.count('__PACKET_JSON__')!=1:
        raise ValueError('invalid packet template')
    seals={}
    for role in ROLES:
        packet,private=assignment(drafts,role,draft_seal['sha256'])
        store(dest/('mapping_'+role+'.json'),private)
        store(dest/('assignment_'+role+'.json'),packet)
        rendered=template.replace('__PACKET_JSON__',json.dumps(packet,ensure_ascii=False).replace('<',r'\u003c'))
        path=dest/('review_'+role+'.zip')
        with ZipFile(path,'x') as z:
            z.writestr('review.html',rendered,compress_type=ZIP_DEFLATED)
            z.writestr('credits/attribution.csv',attribution,compress_type=ZIP_DEFLATED)
            for row in drafts:
                fp=run/row['image']
                if sha256(fp)!=row['sha256']:
                    raise ValueError('photo changed')
                z.write(fp,'images/'+fp.name,compress_type=ZIP_STORED)
        seals[role]=dict(binding=packet['binding'],archive_sha256=sha256(path),items=len(packet['items']),
                         assignment_sha256=sha256(dest/('assignment_'+role+'.json')),
                         mapping_sha256=sha256(dest/('mapping_'+role+'.json')))
    order=sorted((r['key'] for r in drafts),key=lambda k:rank('spotcheck/'+k))
    store(dest/'spotcheck_plan.json',make_plan(order))
    store(dest/'seal.json',dict(roles=seals,worker=sha256(__file__),form=sha256(FORM),
          drafts=draft_seal['sha256'],spotcheck=sha256(dest/'spotcheck_plan.json'),
          provenance=sha256(dest/'provenance.json'),provenance_form=sha256(dest/'provenance_review.csv'),
          credited=sha256(dest/'attribution.csv'),event_hints=sha256(event_file) if events else None,
          status='awaiting two independent humans',accepted_final=0))


def validate_return(packet, submission):
    if (submission.get('origin')!='independent_human' or submission.get('attested') is not True
            or submission.get('binding')!=packet['binding'] or submission.get('role')!=packet['role']):
        raise ValueError('missing human attestation or incorrect assignment')
    reviewer=submission.get('reviewer')
    if not isinstance(reviewer,str) or not reviewer.strip():
        raise ValueError('missing actual reviewer identity')
    answers=submission.get('answers',{})
    items={r['id']:r for r in packet['items']}
    if set(answers)!=set(items):
        raise ValueError('incomplete or unrecognized question IDs')
    for k,r in answers.items():
        if r.get('choice') not in [*items[k]['options'],'uncertain']:
            raise ValueError('invalid choice')
        if r['choice']=='uncertain' and not str(r.get('note','')).strip():
            raise ValueError('uncertain answer needs a reason')
    return reviewer.strip()


def compare(run, paths, dest):
    root=run/'review_packets'
    seal=load(root/'seal.json')
    reviews={}
    reviewers=[]
    for role,path in zip(ROLES,paths,strict=True):
        form=root/('assignment_'+role+'.json')
        link=root/('mapping_'+role+'.json')
        if (sha256(form)!=seal['roles'][role]['assignment_sha256'] or
                sha256(link)!=seal['roles'][role]['mapping_sha256']):
            raise ValueError('assignment changed')
        packet,submission,mapping=load(form),load(path),load(link)
        name=validate_return(packet,submission)
        reviewers.append(' '.join(name.casefold().split()))
        for qid,answer in submission['answers'].items():
            key,frame=mapping[qid]
            reviews.setdefault(key,{}).setdefault(frame,{})[role]=dict(reviewer=name,**answer)
    if len(set(reviewers))!=2:
        raise ValueError('reviewers must be two distinct people')
    cases=[]
    for key,frames in reviews.items():
        flags=[]
        for frame,v in frames.items():
            a,b=v['A']['choice'],v['B']['choice']
            if a!=b or 'uncertain' in (a,b):
                flags.append(frame)
        cases.append(dict(key=key,independent=frames,needs_adjudication=flags))
    store(dest,dict(status='pending adjudication, event verification and spotchecks',
                    inputs=[sha256(p) for p in paths],reviewers=reviewers,
                    n=len(cases),needs_adjudication=sum(bool(x['needs_adjudication']) for x in cases),
                    accepted_final=0,cases=cases))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    s=p.add_subparsers(required=True,dest='stage')
    s.add_parser('build')
    c=s.add_parser('compare')
    c.add_argument('a',type=Path);c.add_argument('b',type=Path);c.add_argument('destination',type=Path)
    args=p.parse_args()
    if args.stage=='build':
        build(args.run)
    else:
        compare(args.run,[args.a,args.b],args.destination)
