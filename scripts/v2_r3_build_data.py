"""Build the R3 train-only evidence corpus. Run with a fresh NAS run directory.

Join sealed P2/R2 public train observations and the final-review train labels.
Write a public feature bank and three shuffled two-exposure supervision files.
"""
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path('/root/nas/spatialframe_tasks/ag-agent-v2')
REPORT = ROOT / 'reports/v2_r3_evidence_sft'
R2 = ROOT / 'artifacts/runs/v2_r2_20261213T150950Z_pengxingchen-91'
SEEDS = (20261125, 20261126, 20261127)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
        return h.hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Fingerprint mismatch {path}')
    return path


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def semantic(option):
    text = re.sub(r'^\s*[A-D]\s*[.)]\s*', '', option, flags=re.I).strip().lower()
    text = re.sub(r'\b(rear|posterior|back)\b', 'hind', text)
    if not re.fullmatch(r'(left|right)( (front|hind)( leg)?)?', text):
        raise ValueError(f'Unknown side option {option!r}')
    return text.removesuffix(' leg')


def normal_box(box, size=(1, 1)):
    if not box or len(box) != 4 or not all(map(math.isfinite, box)):
        return None
    x, y, u, v = [max(0., min(1., p/size[i%2])) for i, p in enumerate(box)]
    return [x,y,u,v] if x < u and y < v else None


def disjoint(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def evidence(mode, proposed, box, margin, flags):
    flags = ['low_margin' if f == 'low_confidence' else f for f in flags]
    flag = next((f for f in flags if f in ('multi_limb_overlap','owner_ambiguous',
                'centerline_ambiguous','low_margin','unavailable')), 'clean')
    if proposed is None and flag == 'clean':
        flag = 'unavailable'
    return dict(mode=mode, proposed=proposed or 'none', box=box,
                status='unavailable' if proposed is None else 'ok' if flag=='clean' else 'low_confidence',
                margin=abs(margin or 0.), flags=flag)


def public_r2(split):
    seal = read(checked(ROOT/'reports/v2_r2_local_stack/seal.json',
                        'bb7ab5cc5a1c6c1553519a734ff66955b1065dc4ac61ec976e3c3f982a935072'))
    name = f'{split}/observations.jsonl'
    with checked(R2/name, seal[name]).open() as stream:
        rows = list(map(json.loads, stream))
    return rows, read(checked(R2/'calibration.json', seal['calibration.json']))['sizes']['4B']


def local_view(item, rec, cut, size):
    if (rec['id'],rec['image_sha256'],rec['public_question']) != (
            item['id'],item['image_sha256'],item['question']):
        raise ValueError('Local public axes differ')
    scored = sorted(zip(rec['scores'], rec['candidates'], strict=True), key=lambda pair:-pair[0])
    candidates = []
    for score,c in scored:
        box = normal_box(c['box'],size)
        name = (c.get('anatomy') or '').replace('_',' ')
        side = name.split()[0] if name and len(item['options'])==2 else name
        candidates.append((box, side if side in item['options'] else None))
    if not scored:
        return evidence('local',None,None,0,[]), []
    gap = scored[0][0]-scored[1][0] if len(scored)>1 else abs(scored[0][0])
    accepted = scored[0][0]>=cut['accept'] and (len(scored)==1 or gap>=cut['gap'])
    box,side = candidates[0]
    return evidence('local',side if accepted else None,box,gap,[] if accepted else ['low_margin']), candidates


def fault(view, kind, candidates):
    if kind == 'boundary':
        return dict(view, status='low_confidence', margin=min(.01,view['margin']),flags='low_margin')
    if view['proposed']=='none':
        return None
    if kind=='flip':
        parts = view['proposed'].split()
        parts[0] = {'left':'right','right':'left'}[parts[0]]
        return dict(view,proposed=' '.join(parts))
    if kind != 'wrong_box':
        raise ValueError(kind)
    for box,side in candidates:
        if side and side!=view['proposed'] and box and view['box'] and disjoint(box,view['box']):
            return dict(view,box=box,proposed=side)
    return None


def summary(view, frame):
    return (f'<reference_frame>{frame}</reference_frame>\n<tool_evidence>mode={view["mode"]}; '
            f'status={view["status"]}; proposed={view["proposed"]}; margin={view["margin"]:.2f}; '
            f'flags={view["flags"]}</tool_evidence>')


def build_bank():
    from mirrorframe.frame_geometry_v2 import parse_reference_frame
    audit = read(ROOT/'reports/paper_p2_dual_stream/audit.json')
    p2 = Path(audit['run'])
    def public(name):
        return read(checked(p2/name,audit['public_inputs'][name]))
    items = public('public_train.json')
    priors = {s:public(f'prior_{s}.json') for s in SEEDS}
    folds_path = ROOT/'reports/v2_r0_readiness/train_5fold.json'
    folds = {r['id']:r for r in read(checked(folds_path, read(folds_path.parent/'seal.json')[folds_path.name]))}
    obs, cuts = public_r2('train')
    bank = []
    for i,(item,rec) in enumerate(zip(items,obs,strict=True)):
        key = item['id']
        if folds[key]['image_sha256']!=item['image_sha256'] or folds[key]['source_group']!=item['group']:
            raise ValueError('Train fold identity')
        row = {k:item[k] for k in ('id','group','image','image_sha256','question','family')}
        row['frame'] = parse_reference_frame(item['question'],item['options'])
        row['options'] = list(map(semantic,item['options']))
        row['fold'] = folds[key]['fold']
        with Image.open(checked(Path(row['image']),row['image_sha256'])) as im:
            row['local'],row['candidates'] = local_view(row,rec,cuts['folds'][row['fold']],im.size)
        geo = item['geo']
        row['hybrid'],row['called_fallback'] = {},{}
        for s in SEEDS:
            prior = priors[s][i]
            if prior['id']!=key:
                raise ValueError('Hybrid axis mismatch')
            vote = prior['side'] if prior['match'] is None else row['options'][prior['match']]
            row['hybrid'][str(s)] = evidence('hybrid',vote,normal_box(geo['box']),geo['gap'],geo['flags'])
            row['called_fallback'][str(s)] = prior['called_fallback']
        bank.append(row)
    if len(bank)!=2247 or len({r['id'] for r in bank})!=2247:
        raise ValueError('Incomplete training set')
    return bank


def schedule(bank, labels, seed):
    rng = random.Random(seed)
    ids = list(range(len(bank)))
    rng.shuffle(ids)
    tasks = {}
    modes = ('local','hybrid')
    def get(i,mode):
        return bank[i]['local'] if mode=='local' else bank[i]['hybrid'][str(seed)]
    for kind,quota in [('wrong_box',449),('flip',450)]:
        count = 0
        for i in ids:
            if i in tasks:
                continue
            choices = [m for m in modes if fault(get(i,m),kind,bank[i]['candidates'])]
            if choices:
                tasks[i] = (kind,rng.choice(choices))
                count += 1
                if count==quota:
                    break
        if count!=quota:
            raise ValueError(f'Insufficient eligible {kind} observations: {count}')
    rng.shuffle(ids)
    rows = []
    for j,i in enumerate(ids):
        r = bank[i]
        n = len(r['options'])
        shifts = rng.sample(range(n),2)
        pair = [tasks.get(i,('direct',None)),('boundary' if j<674 else 'clean',rng.choice(modes))]
        for shift,(kind,mode) in zip(shifts,pair):
            answer = labels[r['id']]
            if answer['n']!=n or answer['family']!=r['family']:
                raise ValueError('Supervision axis mismatch')
            rows.append(dict(id=r['id'],kind=kind,mode=mode,shift=shift,
                target='ABCD'[('ABCD'.index(answer['answer'])-shift)%n]))
    rng.shuffle(rows)
    return rows


def build(run):
    run.mkdir(parents=True,exist_ok=False)
    bank = build_bank()
    file = ROOT/'data/annotations/native_final_review_v2/train_gold.jsonl'
    gold = list(map(json.loads,checked(file,read(file.parent/'manifest.json')['outputs'][file.name]).read_bytes().splitlines()))
    labels = {r['id']:r for r in gold}
    if len(gold)!=len(bank) or set(labels)!={r['id'] for r in bank}:
        raise ValueError('Train label identity')
    write(run/'train_public.json',bank)
    for s in SEEDS:
        write(run/f'train_{s}.json',schedule(bank,labels,s))
    write(run/'corpus_seal.json',{p.name:digest(p) for p in sorted(run.glob('train*.json'))})


if __name__=='__main__':
    build(Path(sys.argv[1]))
