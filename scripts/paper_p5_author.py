"""Author English P5 questions and provisional annotations through the project VLM gateway.

Usage: paper_p5_author.py RUN pilot|author|review. Pilot images are separate from
P5. Authoring sees only a photograph and the requested question format. A second,
stateless request annotates frozen questions. Both outputs are machine-assisted.
"""
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

from PIL import Image, ImageOps
import requests

from mirrorframe.io import sha256
from mirrorframe.vlm_review_api import load_config
from paper_p5_sources import (AGENT, FAMILIES, INAT, LICENSES, TARGET, load, rank,
                              receive, rows, stamp, store)

ENV = Path('/root/nas/spatialframe/.env')
MODEL = 'gpt-4.1'
OPTIONS = {'human2':['Left','Right'], 'animal2':['Left','Right'],
           'animal4':['Left front','Right front','Left hind','Right hind']}
AUTHOR = """You are authoring one original English anatomical laterality question for a research dataset.
Use only this photograph. If it is an illustration, montage or there is no real, uniquely describable
visible target for the requested task, respond {"status":"no_target","reason":"short factual reason"}.
For a photograph with a clear referent, write the question even when you yourself are unsure of the
anatomical answer. Never give an answer. Select a real target by distinctive visible action, contact,
mark or posture. If several subjects are present use a clear neutral visual descriptor for its owner.
Avoid proper names, stereotypical handedness, questions about who the person is, filenames, captions,
and the words left/right/front/hind/rear as hints about the answer. The target must not be defined by
its screen coordinates, closeness to the camera alone, or a vague 'in front' comparison.
Ask which of the owner's own anatomical limbs or parts it is. For paired review, give a short
English noun phrase naming exactly the same visible part and distinctive cue as the question.
Return only JSON: {"status":"ok","body_question":"Which ...?","target":"the ...","owner":"..."}."""
TASK = {
    'human2': 'Photograph of a human. Only arms, hands, wrists, legs, feet or knees; two choices, Left or Right.',
    'animal2':'Photograph of an animal. Ask about a bilateral part with a genuinely distinguishing cue '
              '(eye, ear, horn, wing, or one of two bird feet). Two choices, Left or Right.',
    'animal4':'Photograph of a quadruped. Ask which single leg, paw, hoof or foot has a unique visible cue. '
              'The four options will be Left front, Right front, Left hind, Right hind.'}
REVIEW = """Inspect the photograph and answer just the current question in its requested reference frame.
Return the semantic option in lowercase (or unknown). Mark ambiguous targets, impossible viewpoints,
misleading wording or cues revealing the answer. Give the approximate target center [x,y] in 0..1000
from the image top-left, or null. Return only JSON:
{"choice":"semantic option or unknown","target_xy":null,
"quality":"clear|uncertain|revise","reason":"short observable evidence or ambiguity"}.
Do not guess an invisible anatomical connection."""
QUOTAS = dict(TARGET)


def render_question(family, value):
    if value.get('status') == 'no_target':
        if not isinstance(value.get('reason'), str) or not value['reason'].strip():
            raise ValueError('missing no_target reason')
        return None
    if value.get('status') != 'ok':
        raise ValueError('invalid draft status')
    clean = {}
    for key, limit in [('body_question',350),('target',220),('owner',160)]:
        t = value.get(key)
        if not isinstance(t,str) or not 2 <= len(t.strip()) <= limit or '\n' in t or 'http' in t.lower():
            raise ValueError('malformed '+key)
        clean[key] = t.strip()
    if not clean['body_question'].endswith('?') or not re.search('[a-zA-Z]',clean['body_question']):
        raise ValueError('expected English question')
    target = clean['target'].rstrip('.?')
    clean['screen_question'] = 'On which side of the image’s vertical centerline is '+target+'?'
    clean['options'] = OPTIONS[family]
    return clean


def parse_receipt(task, text, family):
    text = re.sub(r'^.*?\x60\x60\x60(?:json)?\s*','', text.strip(),count=1,flags=re.S) if text.strip().startswith('\x60\x60\x60') else text.strip()
    value = json.loads(text.removesuffix('\x60\x60\x60').strip())
    if not isinstance(value,dict):
        raise ValueError('not an object')
    if task == 'author':
        draft = render_question(family, value)
        return {'status':'ok','draft':draft} if draft else {'status':'no_target','reason':value['reason']}
    options = OPTIONS[family] if task == 'body' else ['Left','Right']
    ans = value.get('choice')
    if not isinstance(ans,str) or ans.lower() not in {v.lower() for v in options} | {'unknown'}:
        raise ValueError('invalid '+task+' answer')
    value['choice'] = ans.lower()
    xy = value.get('target_xy')
    if xy is not None and (not isinstance(xy,list) or len(xy)!=2 or not all(type(v) in (int,float) and 0 <= v <= 1000 for v in xy)):
        raise ValueError('invalid center')
    if value.get('quality') not in ('clear','uncertain','revise') or not isinstance(value.get('reason'),str):
        raise ValueError('invalid machine review')
    return {'status':'ok','review':value}


def request(run, task, rec, cfg, pilot=False):
    family, key = rec['family'], rec['key']
    target = run/('pilot_api' if pilot else 'machine_private')/task/(key+'.json')
    q = rec.get('draft')
    image = Path(rec['image'])
    if not image.is_absolute():
        image = run/image
    if sha256(image) != rec['sha256']:
        raise ValueError('image changed')
    if task == 'author':
        prompt = TASK[family]
    else:
        options = OPTIONS[family] if task == 'body' else ['Left','Right']
        frame = "the subject's anatomical perspective" if task == 'body' else "the displayed image"
        prompt = q[task+'_question']+'\nFrame: '+frame+'\nOptions: '+', '.join(options)
    system = AUTHOR if task=='author' else REVIEW
    fingerprint = hashlib.sha256((MODEL+'\n'+system+'\n'+prompt).encode()).hexdigest()
    binding = dict(model=MODEL, prompt_sha256=fingerprint, image_sha256=rec['sha256'], phase=task)
    if target.exists():
        result = load(target)
        if result['binding'] != binding:
            raise ValueError('cannot mix request protocols')
        return result
    image_url = 'data:image/jpeg;base64,'+base64.b64encode(image.read_bytes()).decode()
    payload = dict(model=MODEL,temperature=0,max_tokens=450,
                   messages=[dict(role='system',content=system),dict(role='user',content=[
                       dict(type='text',text=prompt),dict(type='image_url',image_url={'url':image_url})])])
    headers = {'Authorization':'Bearer '+cfg['VLM_API_KEY']}
    attempts = []
    for n in range(3):
        t = time.monotonic()
        try:
            res = requests.post(cfg['VLM_CHAT_COMPLETIONS_URL'],headers=headers,json=payload,timeout=(12,105),
                                allow_redirects=False)
            audit = dict(status=res.status_code, seconds=time.monotonic()-t)
            attempts.append(audit)
            if res.status_code != 200:
                if res.status_code in (429,500,502,503,504) and n<2:
                    time.sleep(2**(n+1))
                    continue
                raise RuntimeError('gateway HTTP '+str(res.status_code))
            answer = res.json()
            choice = answer['choices'][0]
            text = choice['message'].get('content') or ''
            audit.update(usage=answer.get('usage'),request_id=answer.get('id'),actual_model=answer.get('model'),
                         finish=choice.get('finish_reason'),text=text)
            try:
                parsed = parse_receipt(task,text,family)
            except (IndexError, KeyError, TypeError, ValueError) as e:
                parsed = {'status':'invalid_format','error':type(e).__name__}
            break
        except (requests.Timeout, requests.ConnectionError) as e:
            attempts.append(dict(status=type(e).__name__,seconds=time.monotonic()-t))
            if n==2:
                parsed = {'status':'transport_unresolved'}
                break
            time.sleep(2**n)
        except RuntimeError:
            store(target.with_name(key+'.failure-'+str(time.time_ns())+'.json'), dict(binding=binding,attempts=attempts))
            raise
    receipt = dict(binding=binding, attempts=attempts, received=stamp(), **parsed)
    store(target, receipt)
    return receipt


def pilot(run,cfg):
    # Previously exposed human candidate and animal photos captured before P5's date window.
    directory = Path('data/annotations/pipeline_1k_sources_v2')
    old = next(r for r in rows(directory/'downloads.jsonl') if r['status']=='downloaded')
    meta = next(r for r in rows(Path('data/annotations/pipeline_1k_sources_v1/frozen_candidates.jsonl'))
                if r['sample_id']==old['sample_id'])
    assert sha256(old['path'])==old['sha256']
    records = [('human2',old['sample_id'],Path(old['path']).read_bytes(),{
        'source_page':old['source_page'], 'license':meta['imageinfo']['extmetadata']['LicenseShortName']['value'],
        'artist':meta['imageinfo']['extmetadata']['Artist']['value']})]
    for topic, family in [('Canis latrans','animal4'),('Sylvilagus floridanus','animal2')]:
        obs = receive(INAT, dict(taxon_name=topic,photo_license='cc-by,cc-by-sa,cc0',per_page=10,
                                 d1='2026-02-01',d2='2026-02-15',photos='true'))
        chosen = next((o,p) for o in obs['results'] for p in o['photos'] if p['license_code'] in LICENSES and
                      p['url'].startswith('https://inaturalist-open-data.s3.amazonaws.com/') and '/square.' in p['url'])
        o,p = chosen
        resp = requests.get(p['url'].replace('/square.','/large.'),headers={'User-Agent':AGENT},timeout=35)
        resp.raise_for_status()
        records.append((family,'inat_'+str(p['id']),resp.content,dict(source_page='https://www.inaturalist.org/photos/'+str(p['id']),
            license=p['license_code'],artist=p['attribution'],capture_date=o['observed_on'])))
    outcomes = []
    for family,key,data,license_record in records:
        dest = run/'pilot_pixels'/(key+'.jpg')
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            with Image.open(io.BytesIO(data)) as im:
                frame=ImageOps.exif_transpose(im).convert('RGB')
                frame.thumbnail((1024,1024))
                frame.info.clear()
                frame.save(dest,quality=95,subsampling=0)
        r = dict(key=key,image=str(dest.resolve()),sha256=sha256(dest),family=family)
        result = request(run,'author',r,cfg,True)
        checks = {}
        if result['status']=='ok':
            for frame in ('body','screen'):
                checks[frame] = request(run,frame,dict(r,draft=result['draft']),cfg,True)['status']
        outcomes.append(dict(key=key,family=family,rights=license_record,sha256=r['sha256'],
                             author=result['status'],review=checks))
        print('pilot',family,result['status'],checks,flush=True)
    if not any(r['review']=={'body':'ok','screen':'ok'} for r in outcomes):
        raise ValueError('no end-to-end API pilot passed')
    store(run/'pilot_independent_seal.json',dict(outcomes=outcomes,model=MODEL,worker=sha256(__file__)))


def author(run, cfg):
    assert load(run/'pilot_independent_seal.json')['worker']==sha256(__file__)
    assert load(run/'image_seal.json')['queue']==sha256(run/'author_queue.json')
    pool = load(run/'author_queue.json')
    pilot_keys = {r['key'] for r in load(run/'pilot_independent_seal.json')['outcomes']}
    assert not pilot_keys.intersection(r['key'] for r in pool)
    conf = dict(worker=sha256(__file__), source=sha256(run/'image_seal.json'), quotas=QUOTAS, model=MODEL,
                author_prompt=AUTHOR, review_prompt=REVIEW, task=TASK, options=OPTIONS,
                selection='first structurally valid original question in frozen diversified order; no model accuracy, guessed answer or final prediction used; no_target preserved',
                gateways=4, human_review=None, final_gold=False)
    settings = run/'author_protocol.json'
    if not settings.exists():
        store(settings, conf)
    if load(settings)!=conf:
        raise ValueError('frozen authoring configuration changed')
    all_drafts=[]
    statuses=Counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for family, target in QUOTAS.items():
            candidates = [r for r in pool if r['family']==family]
            kept = 0
            cursor = 0
            while kept < target and cursor < len(candidates):
                batch = candidates[cursor:cursor+min(target-kept,12)]
                cursor += len(batch)
                for row,ans in zip(batch, ex.map(lambda r:request(run,'author',r,cfg),batch), strict=True):
                    statuses[family+'/'+ans['status']] += 1
                    if ans['status']!='ok':
                        continue
                    all_drafts.append(dict(key=row['key'],family=family,image=row['image'],sha256=row['sha256'],
                                           group=row['group'],draft=ans['draft']))
                    kept += 1
                print(family, 'drafts',kept,'seen',cursor,flush=True)
    store(run/'frozen_drafts.json',all_drafts)
    store(run/'draft_seal.json',dict(sha256=sha256(run/'frozen_drafts.json'),protocol=sha256(settings),
                                     outcomes=dict(statuses),counts=dict(Counter(r['family'] for r in all_drafts))))


def review(run,cfg):
    assert sha256(run/'frozen_drafts.json')==load(run/'draft_seal.json')['sha256']
    data=load(run/'frozen_drafts.json')
    jobs=[(frame,r) for r in data for frame in ('body','screen')]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i,_ in enumerate(ex.map(lambda job:request(run,job[0],job[1],cfg),jobs),1):
            if i%40==0:
                print('machine reviews',i,flush=True)
    outputs={frame+'/'+r['key']:sha256(run/'machine_private'/frame/(r['key']+'.json')) for frame,r in jobs}
    store(run/'review_seal.json',dict(drafts=sha256(run/'draft_seal.json'),receipts=outputs,
                                      human_review=None,evidence_verified=False))


if __name__=='__main__':
    run = Path(sys.argv[1])
    config = load_config(ENV)
    {'pilot':pilot,'author':author,'review':review}[sys.argv[2]](run,config)
