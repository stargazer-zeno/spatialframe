"""Acquire licensed P5 source candidates without questions, model predictions or labels.

Usage: paper_p5_sources.py RUN. Writes frozen provenance and a deterministic reserve
queue to a new run. Commons and iNaturalist are queried by public topic. Photographs
must have a capture date after the last historical MirrorQA image revision.
"""
import hashlib
import html
import json
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

from annotation.acquire_pipeline_1k_sources import eligible
from mirrorframe.io import sha256

START = '2026-04-23'
END = '2026-12-07'
SEED = 20260920
AGENT = 'SpatialFrameResearch/1.0 (https://github.com/stargazer-zeno/spatialframe)'
COMMONS = 'https://commons.wikimedia.org/w/api.php'
INAT = 'https://api.inaturalist.org/v1/observations'
HUMAN = ('tennis player', 'table tennis', 'badminton', 'squash player', 'volleyball', 'beach volleyball',
         'javelin', 'discus throw', 'shot put', 'long jump', 'hurdles', 'relay race', 'high jump',
         'artistic gymnastics', 'rhythmic gymnastics', 'trampoline gymnastics', 'pole vault',
         'fencing', 'karate', 'judo', 'taekwondo', 'archery', 'basketball player', 'handball',
         'field hockey', 'ice hockey player', 'softball', 'baseball pitcher', 'cricket batter',
         'rugby player', 'football player kicking', 'goalkeeper', 'figure skating', 'skateboarding',
         'rock climbing', 'bouldering', 'surfing', 'dance performance', 'ballet dancer',
         'wheelchair tennis', 'athletics sprint', 'lacrosse', 'guitar concert', 'violin concert',
         'drummer', 'wheelchair basketball', 'paddle tennis', 'pétanque', 'curling player',
         'canoe slalom', 'hammer throw', 'triple jump', 'speed skating', 'weightlifting',
         'tennis forehand', 'bowling player', 'trumpet concert', 'saxophone concert',
         'orchestra conductor', 'darts player')
QUADRUPEDS = ('Vulpes vulpes', 'Canis latrans', 'Urocyon cinereoargenteus', 'Felis catus',
              'Equus caballus', 'Odocoileus virginianus', 'Odocoileus hemionus', 'Capreolus capreolus',
              'Ovis canadensis', 'Ovis aries', 'Capra ibex', 'Sus scrofa', 'Procyon lotor',
              'Sciurus carolinensis', 'Sciurus vulgaris', 'Ursus americanus', 'Antilocapra americana',
              'Marmota monax', 'Muntiacus reevesi', 'Cervus elaphus', 'Alces alces', 'Canis familiaris')
BILATERAL = ('Sylvilagus floridanus', 'Lepus europaeus', 'Equus asinus', 'Equus ferus',
             'Bos taurus', 'Oryctolagus cuniculus', 'Phoca vitulina', 'Zalophus californianus',
             'Lynx rufus', 'Vulpes vulpes', 'Corvus brachyrhynchos', 'Anas platyrhynchos',
             'Ardea herodias', 'Columba livia', 'Ardea cinerea')
LICENSES = {'cc0', 'cc-by', 'cc-by-sa'}
FAMILIES = ('human2', 'animal4', 'animal2')
TARGET = dict(zip(FAMILIES, (220, 120, 60)))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def rank(key):
    return hashlib.sha256(f'{SEED}/{key}'.encode()).hexdigest()


def plain(value):
    return ' '.join(html.unescape(re.sub('<[^>]*>', ' ', value)).split())


def store(path, obj):
    """Atomically save a new receipt; existing receipts are immutable."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + '\n')
    tmp.replace(path)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def receive(url, params):
    for attempt in range(4):
        try:
            res = requests.get(url, params=params, headers={'User-Agent': AGENT}, timeout=(10, 50))
            if res.status_code == 429:
                time.sleep(min(65, int(res.headers.get('Retry-After', '12'))))
            res.raise_for_status()
            obj = res.json()
            if 'error' in obj:
                raise ValueError(str(obj['error'])[:160])
            return obj
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def capture_date(text):
    dates = set(re.findall(r'\b(20\d\d-[01]\d-[0-3]\d)\b', plain(text)))
    if len(dates) != 1:
        return None
    day = next(iter(dates))
    try:
        date.fromisoformat(day)
    except ValueError:
        return None
    return day if START <= day <= END else None


def commons_records(obj, topic):
    for p in obj.get('query', {}).get('pages', {}).values():
        i = p.get('imageinfo', [{}])[0]
        if not eligible(i):
            continue
        m = i['extmetadata']
        get = lambda k: plain(m.get(k, {}).get('value', ''))
        author, day = get('Artist'), capture_date(get('DateTimeOriginal'))
        name, url = get('LicenseShortName'), get('LicenseUrl')
        if not author or not day or not url or (name != 'CC0' and not name.startswith(('CC BY ', 'CC BY-SA '))):
            continue
        if urlparse(url).hostname not in ('creativecommons.org', 'www.creativecommons.org'):
            continue
        title = p['title']
        if re.search(r'\b(logo|poster|map|drawing|diagram|painting|illustration|icon|ticket|schedule|bracket|badge|chart)\b', title, re.I):
            continue
        image = i.get('thumburl') or i['url']
        if urlparse(image).hostname not in ('upload.wikimedia.org', 'thumb.wikimedia.org'):
            continue
        yield dict(key='commons_'+str(p['pageid']), provider='Wikimedia Commons', family='human2',
                   original_id=str(p['pageid']), topic=topic, title=title, artist=author,
                   license=name, license_url=url, page=i['descriptionurl'], credit=get('Credit'),
                   capture_date=day, group='commons:'+author.casefold()+'|'+day,
                   original_url=i['url'], image_url=image, original_sha1=i['sha1'],
                   restrictions=get('Restrictions'), repository_revision=i['timestamp'])


def inat_records(obj, topic, family):
    for obs in obj.get('results', []):
        day = capture_date(obs.get('observed_on') or '')
        user = obs.get('user') or {}
        if not day or not user.get('id') or obs.get('quality_grade') == 'casual':
            continue
        for photo in obs.get('photos', []):
            license_code = photo.get('license_code')
            source = photo.get('url') or ''
            if license_code not in LICENSES or not photo.get('attribution'):
                continue
            # Explicitly licensed photos are hosted in the Open Data archive.
            if urlparse(source).hostname != 'inaturalist-open-data.s3.amazonaws.com':
                continue
            size = photo.get('original_dimensions') or {}
            if min(size.get('width', 0), size.get('height', 0)) < 400:
                continue
            if not re.search(r'/square\.(jpg|jpeg|png)(?:\?.*)?$', source, re.I):
                continue
            pid = str(photo['id'])
            link = 'https://www.inaturalist.org/photos/'+pid
            yield dict(key='inat_'+pid, provider='iNaturalist', family=family, original_id=pid,
                       observation_id=obs['id'], topic=topic, title=obs['taxon']['name'],
                       artist=photo['attribution'], license=license_code, license_url=link,
                       page=link, credit=photo['attribution'], capture_date=day,
                       group='inat:'+str(user['id'])+'|'+day,
                       original_url=source.replace('/square.', '/original.'),
                       image_url=source.replace('/square.', '/large.'),
                       observation_page='https://www.inaturalist.org/observations/'+str(obs['id']))
            break


def harvest(run):
    if (run/'source_seal.json').exists():
        raise FileExistsError('source queue already sealed')
    specs = [('human2', s) for s in HUMAN] + [('animal4', s) for s in QUADRUPEDS] + [('animal2', s) for s in BILATERAL]
    conf = dict(capture_from=START, capture_until=END, topics=specs, seed=SEED, target=TARGET,
                created_by='AI-assisted P5 collection', accept_source='per-image CC BY, CC BY-SA or CC0, dated photo',
                freeze='metadata before authoring; family, source group diversity and seeded ID order only',
                mirrorqa_snapshot='b328c85, last change to Dataset/images, 2026-04-22',
                human_labels=0, official_evaluation='requires independent labels and separate gold custody',
                worker=sha256(__file__))
    settings = run/'source_protocol.json'
    if settings.exists():
        if load(settings) != conf and json.loads(json.dumps(conf)) != load(settings):
            raise ValueError('source collection configuration changed')
    else:
        store(settings, conf)
    candidates = {}
    snapshots = {}
    for ix, (family, topic) in enumerate(specs):
        snap = run/'source_metadata'/f'{ix:03}.json'
        if family == 'human2':
            endpoint = COMMONS
            params = dict(action='query', format='json', generator='search',
                          gsrsearch=topic+' intitle:2026 filetype:bitmap', gsrnamespace=6, gsrlimit=50,
                          prop='imageinfo', iiprop='extmetadata|url|size|mime|sha1|timestamp', iiurlwidth=960,
                          iiextmetadatafilter='Artist|LicenseShortName|LicenseUrl|Credit|DateTimeOriginal|Restrictions')
        else:
            endpoint = INAT
            params = dict(taxon_name=topic, photo_license='cc-by,cc-by-sa,cc0', photos='true',
                          d1=START, d2=END, quality_grade='research,needs_id', per_page=120, order_by='id', order='desc')
        if not snap.exists():
            data = receive(endpoint, params)
            store(snap, dict(retrieved=stamp(), endpoint=endpoint, params=params, response=data))
            time.sleep(1.1)
        response = load(snap)
        if response['params'] != params:
            raise ValueError('metadata request changed')
        snapshots[snap.name] = sha256(snap)
        parsed = commons_records(response['response'], topic) if family == 'human2' else inat_records(response['response'], topic, family)
        for row in parsed:
            row.update(retrieved=response['retrieved'], metadata_file=snap.name)
            candidates.setdefault(row['key'], row)
        if ix % 10 == 0:
            print(ix, family, len(candidates), flush=True)
    queue = sorted(candidates.values(), key=lambda row:rank(row['key']))
    store(run/'source_queue.json', queue)
    store(run/'source_seal.json', dict(count=len(queue), snapshots=snapshots, protocol=sha256(settings), queue=sha256(run/'source_queue.json')))


if __name__ == '__main__':
    harvest(Path(sys.argv[1]))
