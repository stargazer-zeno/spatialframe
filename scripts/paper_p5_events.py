"""Recover source-event evidence for P5 provenance reviewers using public metadata.

Usage: paper_p5_events.py RUN. Binds Commons visible event categories across both
the historic and new candidate IDs and iNaturalist observation IDs. Category
matches are review flags. Only the human custodian verifies the final grouping.
"""
from collections import defaultdict
from pathlib import Path
import re
import sys
import time

from mirrorframe.io import sha256
from paper_p5_sources import COMMONS, load, receive, stamp, store


def event_categories(categories):
    hints=[]
    for name in categories:
        text=name.removeprefix('Category:')
        if not re.search(r'\b20(25|26)\b',text):
            continue
        # Broad year, country and maintenance categories are unsuitable event identifiers.
        if (re.search(r'\b(open|championships?|cup|games|grand prix|tour|tournament|classic|league|'
                      r'marathon|weltcup|meisterschaft|festival|concert|olympic|meeting|liga|match|'
                      r'series|finals?|trofeo|rally|invitational|trial[s]?|prix|derby|stage|race)\b',text,re.I)
                and not re.search(r'files (by|from)|taken (with|on)|license review|images (from|by)',text,re.I)):
            hints.append(text)
    return sorted(set(hints))


def run_events(run):
    pool=load(run/'author_queue.json')
    prior=load(run/'history.json')
    ids={r['key'] for r in pool if r['provider']=='Wikimedia Commons'}|set(prior['prior_ids'])
    numbers=sorted(int(k.split('_',1)[1]) for k in ids if re.fullmatch('commons_[0-9]+',k))
    categories=defaultdict(set)
    meta={}
    for i in range(0,len(numbers),35):
        batch=numbers[i:i+35]
        continuation={}
        page=0
        while True:
            path=run/'event_metadata'/f'{i:04}-{page:03}.json'
            if path.exists():
                data=load(path)
            else:
                params=dict(action='query',format='json',pageids='|'.join(map(str,batch)),prop='categories',
                            clshow='!hidden',cllimit=500,**continuation)
                data=receive(COMMONS,params)
                store(path,data)
                time.sleep(1.1)
            meta[path.name]=sha256(path)
            for pid,r in data.get('query',{}).get('pages',{}).items():
                categories['commons_'+pid].update(v['title'] for v in r.get('categories',[]))
            continuation=data.get('continue')
            if not continuation:
                break
            page+=1
    events={k:event_categories(v) for k,v in categories.items()}
    prior_by=defaultdict(list)
    for key in prior['prior_ids']:
        for event in events.get(key,[]):
            prior_by[event].append(key)
    output={}
    for r in pool:
        if r['provider']=='iNaturalist':
            output[r['key']]=dict(observation_id=r['observation_id'],observation_page=r['observation_page'],
                                  hints=[],prior_event_candidates={})
        else:
            hints=events.get(r['key'],[])
            output[r['key']]=dict(hints=hints,prior_event_candidates={e:sorted(prior_by[e]) for e in hints if e in prior_by})
    store(run/'event_hints.json',output)
    store(run/'event_seal.json',dict(utc=stamp(),worker=sha256(__file__),history=sha256(run/'history.json'),
        images=sha256(run/'image_seal.json'),snapshots=meta,events=sha256(run/'event_hints.json'),
        commons_pages=len(numbers),scope='public category hints and observer dates; true event membership needs separate review'))


if __name__=='__main__':
    run_events(Path(sys.argv[1]))
