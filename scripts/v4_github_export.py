"""Build the Git-only S3 handoff from a sealed checkout on the producer.

Usage: python scripts/v4_github_export.py NEW_DIR from the v4 root on 91.
Whitelist existing measurements and receipts, exclude gold, text and images.
The resulting directory is checked by v4_github_check.py before publication.
"""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

RUNS = Path('artifacts/runs')
S2 = RUNS/'20261221T161542Z_pengxingchen-91_v4_s2'
T = RUNS/'20261221T163303Z_pengxingchen-91_v4_s3_sympl'
C = RUNS/'20261222T070940Z_pengxingchen-91_v4_s3c_comfort'
D = RUNS/'20261222T072837Z_pengxingchen-91_v4_s3d_fullscope'
E = RUNS/'20261222T085914Z_pengxingchen-91_v4_s3e_readout'
Q = RUNS/'20261224T070828Z_pengxingchen-91_v4_s3_queue'
SCOPE = '9842cc92ed30500345ef7c3279a55b93b6cc82e0ee147cc51f9ea226ae9073c6'
PLAN = 'b36ac00beda08a6b5705ae58372e3b8aed9aa3dd022bcc4fdd9f806aea62ef72'
JOBS = 'f45f8ef30779012e3738f6a77060b643d9c7bdf908d3352ba496dde58b1cdc71'
S2_PIN = '10109c406a58dde1d43444b13a30dd79e8c91ca36ce7185234239daad8949477'
BROWSER = '82907bf6e00cc238913f8890b694344012d751a4302dffd99e948df7d8416063'


def checked(path,expected):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError('Source mismatch: '+str(path))
    return data


def sensor(path,name):
    if Path(name).name!=name:
        raise ValueError(name)
    return checked(path/name,json.loads((path/'seal.json').read_bytes())['files'][name])


def selected(records,fields):
    return [{k:r[k] for k in fields} for r in records]


def collect(dest):
    dest.mkdir(parents=True,exist_ok=False)
    files={}
    def save(name,data):
        if not isinstance(data,bytes):
            data=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
        files[name]=sha256(data).hexdigest()
        (dest/name).write_bytes(gzip.compress(data,compresslevel=6,mtime=0) if name.endswith('.gz') else data)

    s=json.loads(checked(Path('reports/v4_s2_verification/audit.json'),S2_PIN))['artifacts']
    q=json.loads(checked(S2/'queries.json',s['queries.json']))
    save('s2_geometry.json.gz',selected(q,('id','relation','pairs','objects','raw')))
    for name in ('decisions.json','schedule.json','conditional.json','views.jsonl','av_schedule.json','av_decisions.json'):
        save('s2_'+name+'.gz',checked(S2/name,s[name]))

    scope=json.loads(checked(T/'scope/population.json',SCOPE))
    index=json.loads(checked(T/'scope/index.json',scope['files']['index.json']))
    # Retain hashed source groups for resampling without retaining paths or question text.
    save('groups.json.gz',{i:[r['dataset'],r['subset'],r['group'],r['train_overlap']] for i,r in index.items()})
    plan=checked(D/'direct/plan.json',PLAN)
    save('plan.json',plan)
    for ds,h in json.loads(plan)['files'].items():
        if Path(ds).name!=ds:
            raise ValueError(ds)
        data=checked(D/'direct'/(ds+'.json'),h)
        if any(set(j)!={'uid','turn','perm','rgb_files','text_sha'} for j in json.loads(data)):
            raise ValueError('Unexpected job metadata')
        save('orders_'+ds+'.json.gz',data)

    for tag in ('natural','main'):
        save('s3c_'+tag+'.json.gz',sensor(C/tag,'predictions.json'))
    save('s3c_observations.json.gz',sensor(C/'main','observations.json'))
    for name in ('scenes','predictions'):
        save('s3d_'+name+'.jsonl.gz',sensor(D/'replay',name+'.jsonl'))
    patches=map(json.loads,sensor(D/'patch','patch.jsonl').splitlines())
    save('s3d_body.json.gz',{r['uid']:{v:r[v]['predictions'] for v in ('native','reflection')} for r in patches})
    for name in ('pixels','clip'):
        save('s3e_'+name+'.jsonl.gz',sensor(E/'main',name+'.jsonl'))
    save('receipts.json',checked(Q/'receipts.json',JOBS))
    save('manifest.json',dict(version=1,scope=SCOPE,plan=PLAN,uncompressed_sha256=files.copy(),
         evidence_verified=False,producer='7fa36b3e3662948314fc08eed8c8280f3e9e2644'))
    print(len(files),'files, manifest',files['manifest.json'])


if __name__=='__main__':
    collect(Path(sys.argv[1]))
