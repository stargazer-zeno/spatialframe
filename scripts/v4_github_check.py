"""Validate the Git-only handoff without NAS, credentials, network or CUDA.

Usage: python3 scripts/v4_github_check.py [--replay]. The default uses Python
3.10+ stdlib. Optional replay imports NumPy and the tracked S2 geometry only.
Reads reports from this checkout, writes nothing and never touches gpuq.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'reports'
DATA = REPORT/'v4_github/data'
MANIFEST = 'dd6bc588f0d11be650587ffeee7ede8bfdd307f7938732776dca0b04d08ddd5a'
BROWSER = '82907bf6e00cc238913f8890b694344012d751a4302dffd99e948df7d8416063'
SIZE = {'3DSRBench':5157, 'HSSD':1666, 'CV-Bench':1850, 'MirrorQA':1107,
        'BLINK':400, 'COMFORT':9360}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def raw(path,digest=None):
    data=path.read_bytes()
    require(digest is None or sha256(data).hexdigest()==digest,str(path))
    return data


def unpack(path,digest):
    b=raw(path)
    if path.suffix=='.gz':
        b=gzip.decompress(b)
    require(sha256(b).hexdigest()==digest,str(path))
    return b


def plan_check(jobs,ids,calls):
    turns=Counter()
    offsets=set()
    images={}
    for r in jobs:
        uid,perm=r['uid'],r['perm']
        n=len(perm)
        require(set(r)=={'uid','turn','perm','rgb_files','text_sha'},'unexpected job fields')
        require(n in (2,4) and sorted(perm)==list(range(n)) and r['turn']==turns[uid],'order')
        require(perm==list(range(perm[0],n))+list(range(perm[0])),'not cyclic')
        require((uid,perm[0]) not in offsets,'duplicate rotation')
        offsets.add((uid,perm[0]))
        item=(n,tuple(r['rgb_files']))
        require(images.setdefault(uid,item)==item and item[1],'view drift')
        turns[uid]+=1
    require(len(jobs)==calls and set(turns)==ids and all(turns[i]==images[i][0] for i in ids),
            'incomplete rotations')
    return turns,{h for _,views in images.values() for h in views}


def specialist(ds,turns,scope):
    p=REPORT/'v4_s3g_specialist'/ds
    audit=json.loads(raw(p/'audit.json'))
    require(audit['scope']==scope and audit['receipt']['protocol']['dataset']==ds,ds)
    raw(p.parent/'protocol.md',audit['protocol'])
    compare=json.loads(raw(p/'comparison.json',audit['comparison']))
    bounds=json.loads(raw(p/'bounds.json'))
    raw(p/'audit.json',bounds['source'])
    data=json.loads(gzip.decompress(raw(p/'predictions.json.gz',audit['predictions'])))
    require(set(data)==set(turns) and bounds['dataset']==compare['dataset']==ds,'prediction scope')
    full=compare['results']['full']
    for idx,name in enumerate(('strict','displayed'),1):
        stats=full[name]['direct']
        require((stats['n'],stats['calls'])==(len(turns),sum(turns.values())),ds+' denominator')
        require(all(len(data[i][idx])==n for i,n in turns.items()),'rotation predictions')
        require(stats['invalid']==sum(r[idx].count(-1) for r in data.values()),'invalids')
        require(stats['native_invalid']==sum(r[idx][0]<0 for r in data.values()),'native invalids')
    print(ds,'reported strict/displayed/geometry',full['strict']['direct']['correct'],
          full['displayed']['direct']['correct'],full['displayed']['geometry_correct'])


def replay(queries,views,decisions,matched):
    sys.path.insert(0,str(ROOT/'src'))
    from mirrorframe.verification_v4 import hypotheses,visual_evidence
    total=0
    for q,v,r in zip(queries,views,decisions,strict=True):
        uid=q['id']
        require(uid==v['id']==r['id'],'alignment')
        pairs,objects=q['pairs'],q['objects']
        post=hypotheses(pairs,objects,q['relation'])
        for rule in ('none','margin','info','all'):
            old=r['rules'][rule]
            actions=old['actions']
            require(actions==matched[uid]['actions'][rule],'action mismatch')
            if post is None:
                require(not actions,'invalid action')
                choice,p=-1,None
            else:
                evidence=[(k,visual_evidence(k,v[k],pairs,objects)) for k in actions]
                choice,p,_=post.decide(evidence)
            require(choice==old['y']==matched[uid]['answers'][rule],'decision mismatch')
            require((p is None and old['p'] is None) or
                    (p is not None and old['p'] is not None and abs(p-old['p'])<1e-10),'probability drift')
            total+=1
    require(total==3660,'S2 count')
    print('S2 replay MATCH:',total,'decisions, four policies, 915 questions')


def check(run_replay=False):
    m=json.loads(raw(DATA/'manifest.json',MANIFEST))
    hashes=m['uncompressed_sha256']
    require(set(hashes)=={f.name for f in DATA.iterdir()}-{'manifest.json'},'file set')
    for name,h in hashes.items():
        unpack(DATA/name,h)

    def get(name):
        b=unpack(DATA/name,hashes[name])
        return list(map(json.loads,b.splitlines())) if name.endswith('.jsonl.gz') else json.loads(b)

    raw(REPORT/'v4_s3e_readout/readout.html',BROWSER)
    groups=get('groups.json.gz')
    require(Counter(r[0] for r in groups.values())==SIZE,'dataset scope')
    plan=json.loads(raw(DATA/'plan.json',m['plan']))
    require(plan['scope']==m['scope'] and plan['questions']==SIZE,'scope')
    receipts=get('receipts.json')
    require(set(receipts)==set(SIZE)-{'BLINK','HSSD'},'batch')
    images=set()
    for ds,n in SIZE.items():
        name='orders_'+ds+'.json.gz'
        require(hashes[name]==plan['files'][ds],'plan file')
        ids={i for i,r in groups.items() if r[0]==ds}
        turns,views=plan_check(get(name),ids,plan['jobs'][ds])
        images.update(views)
        if ds in receipts:
            r=receipts[ds]
            require((r['questions'],r['calls'])==(n,plan['jobs'][ds]),'batch receipt')
        else:
            specialist(ds,turns,m['scope'])
    require(len(images)==11947 and sum(plan['jobs'].values())==41208,'image or call count')
    print('Plan OK: 19540 questions, 41208 calls, 11947 image hashes. No live queue check.')
    for name,sets in [('s3c_main',{'COMFORT'}),('s3c_natural',{'BLINK','CV-Bench'}),
                      ('s3d_body',{'MirrorQA'})]:
        require(set(get(name+'.json.gz'))=={i for i,r in groups.items() if r[0] in sets},name)
    scenes=get('s3d_scenes.jsonl.gz')
    rows=get('s3d_predictions.jsonl.gz')
    require(len(rows)==6823 and len(scenes)==5418 and {r['key'] for r in rows}=={r['key'] for r in scenes}
            and {r['uid'] for r in rows}=={i for i,r in groups.items() if r[0] in ('3DSRBench','HSSD')},'scenes')
    h=REPORT/'v4_s3h_spatial/matched'
    audit=json.loads(raw(h/'audit.json'))
    require(audit['scope']==m['scope'],'S3h scope')
    matched=json.loads(gzip.decompress(raw(h/'predictions.json.gz',audit['predictions'])))
    results=json.loads(raw(h/'results.json',audit['results']))
    queries=get('s2_geometry.json.gz')
    require(len(queries)==len(matched)==915 and {q['id'] for q in queries}==set(matched),'S2 scope')
    for key,r in results.items():
        ds,subset=key.split('/')
        ids=[i for i in matched if groups[i][0]==ds and (subset=='all' or groups[i][1]==subset)]
        require(len(ids)==r['n'] and len({groups[i][2] for i in ids})==r['groups'],key)
        if ds=='3DSRBench':
            print(key,'reported S2/SymPL',r['scores']['none']['correct'][0],
                  r['scores']['sympl']['correct'][0],'of',len(ids))
    if run_replay:
        replay(queries,get('s2_views.jsonl.gz'),get('s2_decisions.json.gz'),matched)
    print('Git-only checks passed. No gold labels loaded or accuracy recomputed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Replay four frozen S2 policies with NumPy')
    check(parser.parse_args().replay)
