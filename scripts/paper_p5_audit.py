"""Independently verify P5 collection, credits, blinded packets and API receipts.

Usage: paper_p5_audit.py RUN OUT. Writes aggregate evidence only. Freshly compares
selected photographs with the full direct/mirrored history and independently parses
the distributed archives. It does not turn AI annotations into a final score.
"""
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile
from PIL import Image, ImageOps

from mirrorframe.io import sha256, write_json
from paper_p5_sources import END, START, TARGET, load


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pixels_hash(image):
    grid=list(image.convert('L').resize((9,8)).getdata())
    bits=''.join('1' if grid[j]>grid[j+1] else '0' for j in range(72) if j%9<8)
    return int(bits,2)


def charges(paths):
    attempts=0; successful=0; seconds=0.0
    tokens=Counter()
    models=Counter()
    statuses=Counter()
    ids=[]
    for p in paths:
        q=load(p)
        if 'failure_receipts' in q:
            refs=q['failure_receipts']
            assert q['status']=='transport_unresolved' and not q['attempts'] and len(refs)>=3
            for name,h in refs.items():
                raw=p.with_name(name)
                assert sha256(raw)==h
                failed=load(raw)
                assert failed['binding']==q['binding'] and failed['attempts'] and all(a['status']==404 for a in failed['attempts'])
        for item in q['attempts']:
            attempts+=1
            statuses[str(item.get('status'))]+=1
            seconds+=item.get('seconds',0.)
            if item.get('status')!=200:
                continue
            successful+=1
            models[item.get('actual_model') or 'unknown']+=1
            if item.get('request_id'):
                ids.append(item['request_id'])
            for k in ('prompt_tokens','completion_tokens','total_tokens'):
                v=(item.get('usage') or {}).get(k)
                if isinstance(v,int):
                    tokens[k]+=v
    return dict(attempts=attempts,successful_responses=successful,attempt_outcomes=dict(statuses),usage=dict(tokens),actual_models=dict(models),
                summed_request_seconds=seconds,returned_request_ids=len(ids),unique_request_ids=len(set(ids)))


def validate(run,out):
    out.mkdir(parents=True,exist_ok=True)
    source=load(run/'source_seal.json')
    history=load(run/'history.json')
    images=load(run/'image_seal.json')
    drafts=load(run/'draft_seal.json')
    reviews=load(run/'review_seal.json')
    method=load(run/'method_freeze.json')
    packet=run/'review_packets'
    ps=load(packet/'seal.json')
    for fn,val in [('source_protocol.json',source['protocol']),('source_queue.json',source['queue']),
                   ('image_protocol.json',images['config']),('author_queue.json',images['queue']),('image_edges.json',images['edges']),
                   ('frozen_drafts.json',drafts['sha256']),('author_protocol.json',drafts['protocol']),('draft_seal.json',reviews['drafts'])]:
        assert sha256(run/fn)==val,fn
    for name,h in source['snapshots'].items():
        assert sha256(run/'source_metadata'/name)==h
    for path,h in history['files'].items():
        assert sha256(path)==h
    for path,h in method['assets'].items():
        assert sha256(path)==h
    public_pool=load(run/'author_queue.json')
    original=load(run/'source_queue.json')
    by={r['key']:r for r in public_pool}
    selected=load(run/'frozen_drafts.json')
    n=len(selected);counts=Counter(r['family'] for r in selected)
    assert len({r['sha256'] for r in selected})==n and len({r['key'] for r in selected})==n
    author_dir=run/'machine_private/author'
    # Reconstruct the first N eligible drafts using only sealed public order and author disposition.
    expected=[]
    seen_status=Counter()
    for family,target in TARGET.items():
        kept=0
        for r in public_pool:
            if r['family']!=family or kept==target:
                continue
            receipt=load(author_dir/(r['key']+'.json'))
            assert receipt['binding']['image_sha256']==r['sha256']
            seen_status[family+'/'+receipt['status']]+=1
            if receipt['status']=='ok':
                expected.append(r['key'])
                kept+=1
    assert expected==[r['key'] for r in selected]
    assert dict(seen_status)==drafts['outcomes']
    historical=[(int(pair[0],16), int(pair[1],16)) for pair in history['fingerprints'].values()]
    historical_shas=set(history['fingerprints'])
    prior_ids=set(history['prior_ids'])
    prior_events=set(history['prior_groups'])
    forbidden_days=set(history['commons_dates'])
    selected_hashes=set()
    new=[]
    family_qc={}; sources=Counter()
    unknown_answers=Counter()
    pair_quality=Counter()
    machine_export=[]
    metadata={}
    for r in selected:
        k=r['key'];s=by[k]
        assert k not in prior_ids and s['group'] not in prior_events
        assert s['provider']!='Wikimedia Commons' or s['capture_date'] not in forbidden_days
        assert START<=s['capture_date']<=END and s['artist'] and s['license_url'] and s['original_id']
        snapshot=s['metadata_file']
        if snapshot not in metadata:
            metadata[snapshot]=load(run/'source_metadata'/snapshot)['response']
        if s['provider']=='Wikimedia Commons':
            info=metadata[snapshot]['query']['pages'][s['original_id']]['imageinfo'][0]
            rights=info['extmetadata']
            assert rights['LicenseShortName']['value']==s['license'] and rights['LicenseUrl']['value']==s['license_url']
            assert info['sha1']==s['original_sha1'] and info['descriptionurl']==s['page']
        else:
            obs=next(o for o in metadata[snapshot]['results'] if o['id']==s['observation_id'])
            photo=next(x for x in obs['photos'] if str(x['id'])==s['original_id'])
            assert photo['license_code']==s['license'] and photo['attribution']==s['credit'] and obs['observed_on']==s['capture_date']
        assert s['sha256'] not in historical_shas and s['received_sha256'] not in historical_shas
        assert sha256(run/r['image'])==s['sha256']==r['sha256']
        a,b=(int(v,16) for v in s['fingerprint'])
        with Image.open(run/r['image']) as im:
            assert not im.getexif() and (pixels_hash(im),pixels_hash(ImageOps.mirror(im)))==(a,b)
        for variants in (historical,new):
            assert all(min((a^x).bit_count(),(b^x).bit_count(),(a^y).bit_count(),(b^y).bit_count())>8 for x,y in variants)
        new.append((a,b))
        selected_hashes.add(s['sha256']);sources[s['provider']]+=1
        private=dict(id=Path(r['image']).stem,source_id=k,image=r['image'],image_sha256=s['sha256'],
                     family=r['family'],body_question=r['draft']['body_question'],screen_question=r['draft']['screen_question'],
                     label_origin='third_party_model_preannotation',gold=None,human_review=None,evidence_verified=False)
        frame_qualities=[]
        for frame in ('body','screen'):
            path=run/'machine_private'/frame/(k+'.json')
            assert sha256(path)==reviews['receipts'][frame+'/'+k]
            check=load(path)
            assert check['binding']['phase']==frame and check['binding']['image_sha256']==s['sha256']
            quality=check.get('review',{}).get('quality',check['status'])
            family_qc.setdefault(r['family']+'/'+frame,Counter())[quality]+=1
            frame_qualities.append(quality)
            if check.get('review',{}).get('choice')=='unknown':
                unknown_answers[frame]+=1
            private[frame]=dict(status=check['status'],model_output=check.get('review'),receipt_sha256=sha256(path))
        pair_quality['both_clear' if frame_qualities==['clear','clear'] else 'one_or_both_flagged']+=1
        machine_export.append(private)
    assert len(reviews['receipts'])==2*n
    event_stats={}
    if ps.get('event_hints'):
        event_manifest=load(run/'event_seal.json')
        assert sha256(run/'event_hints.json')==ps['event_hints']==event_manifest['events']
        for key,h in event_manifest['snapshots'].items():
            assert sha256(run/'event_metadata'/key)==h
        hints=load(run/'event_hints.json')
        event_stats=dict(source_metadata_calls=len(event_manifest['snapshots']),
            animal_observation_ids=sum(bool(hints[r['key']].get('observation_id')) for r in selected),
            commons_with_event_hint=sum(bool(hints[r['key']]['hints']) for r in selected),
            selected_with_possible_prior_event=sum(bool(hints[r['key']]['prior_event_candidates']) for r in selected))
    for role,info in ps['roles'].items():
        path=packet/('review_'+role+'.zip')
        assert sha256(path)==info['archive_sha256']
        with ZipFile(path) as archive:
            content=archive.read('review.html').decode()
            item_data=json.loads(re.search(r'<script type="application/json" id="packet">(.*?)</script>',content,re.S)[1])
            assert item_data['role']==role and item_data['binding']==info['binding']
            items=item_data['items']
            assert len(items)==len({i['id'] for i in items})==n*2
            assert all(set(i)=={'id','image','question','frame','options'} for i in items)
            assert Counter(i['frame'] for i in items)=={'body':n,'screen':n}
            allowed_files={i['image'] for i in items}
            assert set(archive.namelist())==allowed_files|{'review.html','credits/attribution.csv'}
            assert {digest(archive.read(name)) for name in allowed_files}==selected_hashes
            credits=csv.DictReader(io.StringIO(archive.read('credits/attribution.csv').decode('utf-8-sig')))
            assert {'images/'+c['file'] for c in credits if c['creator'] and c['license'] and c['source'] and c['license_terms']}==allowed_files
            binding=digest(json.dumps(items,sort_keys=True,ensure_ascii=False).encode())
            assert binding==info['binding']
    qc=load(packet/'spotcheck_plan.json')
    members=[k for g in qc['groups'] for k in g['members']]
    assert len(set(members))==len(members)==n and all(g['sampled_id'] in g['members'] for g in qc['groups'])
    parts={}
    for root in ('pilot_api','machine_private'):
        for dirname in sorted((run/root).iterdir()):
            if dirname.is_dir():
                parts[root+'/'+dirname.name]=charges(sorted(dirname.glob('*.json')))
    total=charges(sorted((run/'pilot_api').glob('*/*.json'))+sorted((run/'machine_private').glob('*/*.json')))
    # Keep model answers away from distributed assignments and the Git-tracked report.
    packed=gzip.compress(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in machine_export).encode(),mtime=0)
    machine_path=run/'machine_private/preannotations.jsonl.gz'
    if machine_path.exists():
        assert machine_path.read_bytes()==packed
    else:
        machine_path.write_bytes(packed)
    reports=dict(metadata_sources=len(original),metadata_snapshots=len(source['snapshots']),metadata_families=dict(Counter(r['family'] for r in original)),
         sampled=images['sampled'],downloaded=images['successful'],known_provenance_metadata_excluded=images['prior_metadata_excluded'],
         after_image_screen=images['screened'],near_edges=len(load(run/'image_edges.json')),
         history_unique_hashes=len(historical_shas),official_records_checked=history['official_input_rows'],
         drafts=n, draft_families=dict(counts),draft_sources=dict(sources),provisional_groups=len({r['group'] for r in selected}),
         author_dispositions=dict(seen_status),blind_tasks_per_human=2*n,planned_spotchecks=len(qc['groups']),quality=family_qc,
         machine_unknown_per_frame={f:unknown_answers[f] for f in ('body','screen')},machine_pair_quality=dict(pair_quality),
         selected_history_image_matches=0,known_provider_id_or_group_overlaps=0,
         event_review=event_stats,human_verified_groups=None,independent_human_submissions=0,accepted_final_questions=0,final_predictions=0,
         strong_direct_evaluation_calls=0,gpu_hours=0,phase='candidate collection and machine preannotation',
         api_per_phase=parts,api_total=total,invoiced_amount=None)
    write_json(out/'metrics.json',reports)
    check=dict(status='passed',scope='collection and preannotation only',source_snapshots=len(source['snapshots']),
               methods_bound=len(method['assets']),history_images=len(historical_shas),selected_images=n,
               separate_blind_packets=len(ps['roles']),sealed_single_frame_machine_reviews=len(reviews['receipts']),
               tests='hash and membership checks; selection replay; mirror-Hamming to the entire history and other selected photos; ZIP allowlist, credits, no labels',
               independent_human_gold_available=False)
    write_json(out/'independent_recount.json',check)
    write_json(out/'protocol.json',dict(methods=method,sources=load(run/'source_protocol.json'),
             images=load(run/'image_protocol.json'),authoring=load(run/'author_protocol.json'),
             human='two independent blind returns, adjudicate disagreements, verify events/sources, 1 per frozen group of 20 with whole-group escalation',
             collection_design='one English body item per photo and a separate English screen counterpart; pair is a diagnostic, count body only'))
    keys=['source_freeze.json','source_seal.json','history.json','image_seal.json','pilot_independent_seal.json','author_protocol.json','draft_seal.json',
          'review_seal.json','review_packets/seal.json','method_freeze.json']
    if event_stats:
        keys.append('event_seal.json')
    if (run/'final_entrypoint_seal.json').exists():
        entry=load(run/'final_entrypoint_seal.json')
        assert entry['method_freeze']==sha256(run/'method_freeze.json')
        for path,h in entry['code'].items():
            assert sha256(path)==h
        keys.append('final_entrypoint_seal.json')
    write_json(out/'audit.json',dict(run=str(run.resolve()),upstream_commit='acd259ff594ee0d88a5e9ee5cc1289f8cf170a7d',
             receipts={key:sha256(run/key) for key in keys},
             packages={role:{'path':str((packet/('review_'+role+'.zip')).resolve()),**info} for role,info in ps['roles'].items()},
             custodian_only_machine_labels=dict(path=str(machine_path.resolve()),sha256=sha256(machine_path),n=len(machine_export)),
             scripts={str(p):sha256(p) for p in sorted(Path('scripts').glob('paper_p5_*'))},
             outputs={name:sha256(out/name) for name in ('metrics.json','protocol.json','independent_recount.json')}))
    return reports


if __name__=='__main__':
    validate(Path(sys.argv[1]),Path(sys.argv[2]))
