"""Verify the frozen S1 pilot and emit a compact report. Usage: CACHE RUN NEW_REPORT.

Checks public splits, provenance, review draws, and the dev metric. Reserved
answers are only checksummed. The quarantine list contains no response labels.
"""
from collections import Counter, defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

from mirrorframe.spatial_input_v4 import parse_limb
from v4_s1_history import describe, digest, ROOT
from v4_s1_packet import read, save, screen
from v4_s1_sources import inventory, SEED, PIN
from v4_s1_dev import measure, PIN as POSE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def filehash(path):
    return digest(path.read_bytes())


def historical_flickr(cache, ids):
    with ZipFile(cache/'annotations.zip') as z:
        photos={r['id']:int(Path(r['flickr_url']).name.split('_')[0])
                for s in ('train','val')
                for r in json.loads(z.read(f'annotations/captions_{s}2017.json'))['images']
                if r['id'] in ids}
    require(set(photos)==ids,'incomplete provenance')
    return set(photos.values())


def review_check(rows, batches):
    order=[r['id'] for r in rows]
    require(len(order)==len(set(order)), 'duplicate key')
    require(len(batches)==(len(order)+19)//20,'missing batch')
    for i,b in enumerate(batches):
        require(b['group']==order[i*20:i*20+20] and b['sample'] in b['group'],'invalid draw')


def contrast_stats(rows,truth,predictions):
    by_image=defaultdict(dict)
    texts={r['id']:r['question'] for r in rows}
    counts=defaultdict(Counter)
    for t in truth:
        key=t['id']
        require(not t['evidence_verified'] and t['human_review'] is None,'expected automatic labels')
        q=parse_limb(texts[key])
        require((q.part,q.body,q.upper)==(t['part'],t['body'],t['upper']),'parser mismatch')
        by_image[t['group']][t['kind']]=t
        counts[texts[key]][t['answer']]+=1
    # Leave out the whole image. Each of its four strings is distinct.
    def language_only(t):
        c=counts[texts[t['id']]].copy()
        c[t['answer']]-=1
        return int(c[1]>c[0])
    summary=defaultdict(Counter)
    text_hits=0
    for group in by_image.values():
        require(len(group)==len({texts[t['id']] for t in group.values()})==4,'incomplete contrast')
        base=group['base']
        text_hits+=sum(language_only(t)==t['answer'] for t in group.values())
        for kind,t in group.items():
            if kind=='base':
                continue
            require((base['body']!=t['body'])==(kind=='frame') and
                    (base['anatomical_index']!=t['anatomical_index'])==(kind=='entity') and
                    base['part']==t['part'],'bad contrast')
            a,b=(predictions[v['id']] for v in (base,t))
            ok=a is not None and b is not None and None not in (a['aware'],b['aware'])
            flip=base['answer']!=t['answer']
            c=summary[kind]
            c['pairs']+=1
            c['label_change']+=int(flip)
            c['both_right']+=int(ok and a['aware']==base['answer'] and b['aware']==t['answer'])
            c['prediction_change']+=int(ok and a['aware']!=b['aware'])
            c['correct_change_status']+=int(ok and (a['aware']!=b['aware'])==flip)
    return dict(pairs=dict(summary),leave_image_out_text_hits=text_hits,
                left_labels=sum(t['answer']==0 for t in truth),questions=len(rows))


def audit(cache,run,report):
    cohort=run/'cohort'
    seal=read(cohort/'manifest.json')
    require(seal['seed']==SEED+1 and seal['actual_human_reviews']==0 and
            not seal['evidence_verified'],'wrong pilot')
    for parent,items in [(run,seal['inputs']),(cohort,seal['files'])]:
        for key,expected in items.items():
            require(filehash(parent/key)==expected,'unsealed '+key)
    history=read(run/'history.json')
    source=read(cohort/'sources.json')
    pool=inventory(cache)
    queue=read(run/'queue.json')
    require(queue==pool[:520],'selection order')
    records=list(map(json.loads,(run/'inventory.jsonl').read_text().splitlines()))
    require(len(records)==len(queue),'missing downloads')
    for r,q in zip(records,queue):
        require(all(r[k]==v for k,v in q.items()) and r['license_id']==4,'queue mismatch')
        image=cache/'images'/f"{r['coco']}.jpg"
        require(describe(image.read_bytes(),r['sha'])==r['dh'],'photo changed')
    eligible,excluded=screen(history,records)
    require({str(k):v for k,v in excluded.items()}==read(cohort/'excluded.json'),'screen mismatch')
    random.Random(SEED+1).shuffle(eligible)
    require(source=={r['sha']:r for r in eligible[:360]},'selection mismatch')
    old=historical_flickr(cache,set(history['coco_ids']))
    blocks={k//100000 for k in old}
    require(not old.intersection(r['flickr'] for r in source.values()),'repeated photo')
    flags={}
    hashes={}
    for name,part in [('dev',eligible[:60]),('reserved',eligible[60:360])]:
        rows=read(cohort/f'{name}.public.json')
        require(Counter(r['image_sha256'] for r in rows)==Counter({p['sha']:4 for p in part}),'split leakage')
        for r in rows:
            require(set(r)=={'id','image_sha256','question','options'} and
                    r['id']==digest((r['image_sha256']+'|'+r['question']).encode()) and
                    r['options']==['left','right'] and parse_limb(r['question']) is not None,'public schema')
        batches=read(cohort/f'{name}.review.json')
        review_check(rows,batches)
        folder=run/f'review-{name}'
        require(read(folder/'status.json')['pending']==[b['sample'] for b in batches],'review order')
        flags[name]=[p['sha'] for p in part if p['flickr']//100000 in blocks]
        hashes[name]=filehash(folder/f'{name}.html')
    # No replacement is silently added to either frozen split.
    spare=[p['sha'] for p in eligible[360:] if p['flickr']//100000 not in blocks]
    dev=read(cohort/'dev.public.json')
    truth=read(cohort/'dev.private.json')
    pred=read(run/'dev_predictions.json')
    pilot=read(run/'pilot.json')
    require(set(pred)=={r['id'] for r in dev}=={t['id'] for t in truth} and
            all(t['id']==r['id'] and t['group']==r['image_sha256'] for t,r in zip(truth,dev)),
            'misaligned answers')
    require(pilot['results']==measure(truth,pred) and pilot['sha256']==POSE and
            not pilot['evidence_verified'],'score mismatch')
    controls=contrast_stats(dev,truth,pred)
    scripts=[*sorted((ROOT/'scripts').glob('v4_s1_*.py')),ROOT/'src/mirrorframe/spatial_input_v4.py']
    out=dict(run=run.name,archive_sha256=PIN,terms_sha256=filehash(cache/'terms.htm'),
             available=len(pool),checked=len(records),historical_flickr=len(old),
             hash_ordered_inputs={str(p.relative_to(ROOT)):filehash(p) for p in scripts},
             environment={k:version(k) for k in ('numpy','Pillow','onnxruntime','rtmlib','requests')},
             python=sys.version.split()[0],blind_pages=hashes,manifest_sha256=filehash(cohort/'manifest.json'),
             dev_predictions_sha256=filehash(run/'dev_predictions.json'),dev_controls=controls,
             quarantine={k:len(v) for k,v in flags.items()},spares=len(spare),evidence_verified=False)
    report.mkdir(parents=True)
    save(report/'quarantine.json',dict(suspect=flags,unused_order=spare))
    out['quarantine_sha256']=filehash(report/'quarantine.json')
    for k,p in [('pilot.json',run/'pilot.json'),('manifest.json',cohort/'manifest.json')]:
        (report/k).write_bytes(p.read_bytes())
    save(report/'audit.json',out)
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
