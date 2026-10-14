"""Calibrate finite input candidates on unused train reserves, then freeze dev.

Usage: python -m mirrorframe.input_search prepare|tools|calibration|select|dev.
Inputs accepted main/reserve pairs, the completed SFT adapter and pinned tools;
outputs immutable tool/inference runs and a predeclared guarded selection. No
candidate is chosen using dev answers. Reviewed and deployable winners differ.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .io import read_jsonl,write_json,sha256,safe_image
from .input_variants import GROUPS,REVIEWED,AUTOMATIC,frame_of,observations,render_views,request,parse
from .expansion_diagnostic import run_id, versions
from .overlay_diagnostic import free_gpus
from .paired_diagnostic import IMAGES
from .provenance import snapshot

ROOT=Path('artifacts/input_search_v1')
VIEWS=Path('artifacts/tool_views/input_search_v1')
MAIN=Path('data/annotations/assisted_reviewed_v3/pairs.jsonl')
RESERVE=MAIN.with_name('reserve_pairs.jsonl')


def source_hashes():
    names=('input_search.py','input_variants.py','assisted_sft.py','expansion_diagnostic.py',
           'pose_diagnostic.py','overlay_diagnostic.py','paired_diagnostic.py','model.py','io.py','fixed_tools.py','provenance.py')
    return {n:sha256(Path(__file__).with_name(n)) for n in names}


def gold_rows(split):
    main=read_jsonl(MAIN);reserve=read_jsonl(RESERVE)
    if split=='calibration':return sorted([r for r in reserve if r['split']=='train'],key=lambda r:r['sample_id'])
    if split=='dev_old':return sorted([r for r in main if r['split']=='dev'],key=lambda r:r['sample_id'])
    if split=='dev_new':return sorted([r for r in reserve if r['split']=='dev'],key=lambda r:r['sample_id'])
    if split=='dev':return gold_rows('dev_old')+gold_rows('dev_new')
    raise ValueError('invalid split')


def prepare():
    if ROOT.exists():raise FileExistsError('preserve existing experiment version')
    manifest=json.loads(MAIN.with_name('manifest.json').read_text())
    for file in (MAIN,RESERVE):
        if sha256(file)!=manifest['artifact_sha256'][str(file)]:raise ValueError('accepted dataset changed')
    main=read_jsonl(MAIN);reserve=read_jsonl(RESERVE)
    if {r['source_group'] for r in main}&{r['source_group'] for r in reserve}:raise ValueError('main/reserve overlap')
    if Counter(r['split'] for r in reserve)!={'train':106,'dev':40}:raise ValueError('reserve size changed')
    all_sources=defaultdict(set)
    for row in main+reserve:
        all_sources[row['source_group']].add(row['split'])
        if row['evidence_verified'] is not False or row['label_origin']!='machine_assisted_human_reviewed':raise ValueError('unexpected provenance')
        if frame_of(row['question'])!=row['frame']:raise ValueError('question/frame mismatch')
    if any(len(v)!=1 for v in all_sources.values()):raise ValueError('cross-split source')
    parent_root=Path('artifacts/assisted_sft_v1')
    parent=json.loads((parent_root/'protocol.json').read_text())
    training=Path(json.loads((parent_root/'execution.json').read_text())['path'])
    from .assisted_sft_eval import adapter_identity
    adapter=adapter_identity(training)
    ROOT.mkdir(parents=True);VIEWS.mkdir(parents=True,exist_ok=False)
    items={}
    for split in ('calibration','dev_old','dev_new'):
        for row in gold_rows(split):
            original=safe_image(IMAGES,row['image']);obs=observations(row)
            overlay=VIEWS/(row['sample_id']+'_review.png');crop=VIEWS/(row['sample_id']+'_review_crop.png')
            crop_meta=render_views(original,obs,overlay,crop)
            items[row['sample_id']]=dict(sample_id=row['sample_id'],question=row['question'],split=split,
                image=str(original),image_sha256=sha256(original),review_observations=obs,
                review_image=str(overlay),review_sha256=sha256(overlay),review_crop=str(crop),
                review_crop_sha256=sha256(crop),review_crop_metadata=crop_meta)
    write_json(ROOT/'inputs.json',items)
    tools_parent=json.loads(Path('artifacts/expansion_eval_v1/protocol.json').read_text())
    protocol=dict(name='input_search_v1',frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=source_hashes(),
        main_sha256=sha256(MAIN),reserve_sha256=sha256(RESERVE),inputs_sha256=sha256(ROOT/'inputs.json'),
        model=parent['model'],model_download=parent['model_download'],training_run=str(training),adapter_sha256=adapter['adapter_sha256'],
        packages=parent['provenance']['packages'],weight_files=parent['provenance']['weight_files'],
        seed=20260920,max_pixels=262144,max_new_tokens=256,do_sample=False,enable_thinking=False,
        groups=list(GROUPS),calibration_pairs=53,dev_old_pairs=80,dev_new_pairs=20,
        selection=dict(body_recall_tolerance=0.05,guard='each body-side recall >= anchor recall minus0.05; missing/format counts wrong',
            reviewed_anchor='CR',deployable_anchor='C0',reviewed_candidates=list(REVIEWED),deployable_candidates=list(AUTOMATIC),
            no_tool_candidates=['C0','F0'],ranking=['pair_correct','total_correct','macro_recall_across_frame_and_side','negative_generated_tokens','earlier_frozen_group_order'],
            dev_groups='C0/CR/CT plus winners and their R/T counterpart, frozen before any dev inference'),
        views='All conditions at most one image and262144 pixels. Crop retains owner+target with15% context, no reflection; actual visual tokens may differ.',
        state_scoring='S variants require exactly state+semantic_answer with typed state fields; score declared semantic answer. No claim that predicted state is independently verified.',
        tool_parent=tools_parent,tool_parent_sha256=sha256('artifacts/expansion_eval_v1/protocol.json'),
        scope='Finite search on53 unused train-reserve pairs;20 unused dev-reserve pairs reported separately, same corpus and assisted provenance, not independent final.',
        evidence_verified=False,resume_supported=False,user_authorization='Two consecutive stages with assistant result inspection, followed by joint human inspection; no replacement of human annotation provenance.')
    write_json(ROOT/'protocol.json',protocol)
    return verify()


def verify():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    if protocol['source_sha256']!=source_hashes():raise ValueError('frozen source changed')
    for file,digest in [(MAIN,protocol['main_sha256']),(RESERVE,protocol['reserve_sha256']),(ROOT/'inputs.json',protocol['inputs_sha256'])]:
        if sha256(file)!=digest:raise ValueError('frozen dataset/input changed')
    for item in json.loads((ROOT/'inputs.json').read_text()).values():
        for path,digest in [('image','image_sha256'),('review_image','review_sha256'),('review_crop','review_crop_sha256')]:
            if sha256(item[path])!=item[digest]:raise ValueError('frozen image changed')
    if json.loads((Path(protocol['model'])/'.spatialframe-download.json').read_text())!=protocol['model_download']:raise ValueError('base model manifest changed')
    for name,digest in protocol['adapter_sha256'].items():
        if sha256(Path(protocol['training_run'])/name)!=digest:raise ValueError('final SFT adapter changed')
    import importlib.metadata
    for name,version in protocol['packages'].items():
        if version is not None and importlib.metadata.version(name)!=version:raise ValueError('model dependency changed: '+name)
    if versions()!=protocol['tool_parent']['packages']:raise ValueError('tool dependencies changed')
    for item in protocol['weight_files']:
        stat=(Path(protocol['model'])/item['name']).stat()
        if stat.st_size!=item['bytes'] or stat.st_mtime_ns!=item['mtime_ns']:raise ValueError('base weight metadata changed')
    for name,expected in protocol['tool_parent']['tool_weight_stats'].items():
        stat=Path(name).stat()
        if dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)!=expected:raise ValueError('tool weights changed')
    return protocol


def compute_tools():
    protocol=verify();items=json.loads((ROOT/'inputs.json').read_text());output=Path('artifacts/runs')/run_id('input_search_tools');output.mkdir(parents=True)
    index=ROOT/'tools_execution.json';write_json(index,dict(path=str(output),status='running'))
    write_json(output/'config.json',dict(protocol_sha256=sha256(ROOT/'protocol.json'),provenance=snapshot(output,protocol['model'])))
    from .fixed_tools import AutomaticLocator
    from PIL import Image
    try:
        reused={}
        for file in ('artifacts/fixed_tool_v1/results/tools.jsonl','artifacts/expansion_eval_v1/results/tools.jsonl'):
            for row in read_jsonl(file):
                if row['sample_id'] in items and items[row['sample_id']]['split']=='dev_old':
                    if row['sample_id'] in reused:raise ValueError('duplicate old tool ID')
                    reused[row['sample_id']]=dict(row,reused_from=file,reused_file_sha256=sha256(file))
        if len(reused)!=160:raise ValueError('old dev tool coverage mismatch')
        parent=protocol['tool_parent'];locator=AutomaticLocator(parent['grounding_path'],parent['pose_manifest']['path'])
        records=0;calls=0
        with (output/'tools.jsonl').open('x') as stream:
            for sid,item in sorted(items.items()):
                if sid in reused:
                    row=reused[sid]
                    if row['image_sha256']!=item['image_sha256'] or sha256(row['view_path'])!=row['view_sha256']:raise ValueError('reused tool changed')
                else:
                    with Image.open(item['image']) as image:row=locator(image.convert('RGB'),item['question'])
                    row.update(sample_id=sid,image_sha256=item['image_sha256'],reused_from=None);calls+=1
                if row['status']=='ok':
                    overlay=output/(sid+'_tool.png');crop=output/(sid+'_crop.png')
                    meta=render_views(item['image'],row['observations'],overlay,crop)
                    if sid in reused and sha256(overlay)!=row['view_sha256']:raise ValueError('reused renderer differs')
                    row.update(view_path=str(overlay),view_sha256=sha256(overlay),crop_path=str(crop),crop_sha256=sha256(crop),crop_metadata=meta)
                else:
                    if row['observations']:raise ValueError('unavailable tool carries observations')
                    row.update(view_path=item['image'],view_sha256=item['image_sha256'],crop_path=item['image'],crop_sha256=item['image_sha256'],crop_metadata=None)
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();records+=1
                write_json(output/'status.json',dict(status='running',records=records,new_tool_questions=calls,last_sample=sid))
                print('TOOL',records,row['status'],'reused' if sid in reused else 'new',flush=True)
        write_json(output/'status.json',dict(status='complete',records=records,new_tool_questions=calls))
        write_json(index,dict(path=str(output),status='complete',tools_sha256=sha256(output/'tools.jsonl'),records=records,new_tool_questions=calls))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc)));write_json(index,dict(path=str(output),status='failed',error=repr(exc)));raise


def tool_records():
    index=json.loads((ROOT/'tools_execution.json').read_text());file=Path(index['path'])/'tools.jsonl'
    if index['status']!='complete' or sha256(file)!=index['tools_sha256']:raise ValueError('complete immutable tools required')
    records=read_jsonl(file)
    if len(records)!=306 or len({r['sample_id'] for r in records})!=306:raise ValueError('tools coverage mismatch')
    for row in records:
        if sha256(row['view_path'])!=row['view_sha256'] or sha256(row['crop_path'])!=row['crop_sha256']:raise ValueError('tool view changed')
    return {r['sample_id']:r for r in records}


def infer(split):
    protocol=verify();items=json.loads((ROOT/'inputs.json').read_text());tools=tool_records()
    if split=='calibration':groups=list(GROUPS);subset=[r for r in items.values() if r['split']=='calibration'];selection=None
    else:
        selection=json.loads((ROOT/'selection.json').read_text())
        if selection['protocol_sha256']!=sha256(ROOT/'protocol.json'):raise ValueError('selection protocol differs')
        groups=selection['dev_groups'];subset=[r for r in items.values() if r['split']!='calibration']
    output=Path('artifacts/runs')/run_id('input_search_'+split);output.mkdir(parents=True);index=ROOT/(split+'_execution.json')
    write_json(index,dict(path=str(output),status='starting'))
    try:
        began=time.monotonic()
        while True:
            available,raw=free_gpus()
            if available:break
            if time.monotonic()-began>=60:raise RuntimeError('GPU unavailable after60s; no background waiter')
            time.sleep(min(10,max(0,60-(time.monotonic()-began))))
        gpu,uuid=available[0];os.environ['CUDA_VISIBLE_DEVICES']=uuid
        write_json(output/'gpu.json',dict(index=gpu,uuid=uuid,before_load=raw))
        write_json(output/'config.json',dict(protocol_sha256=sha256(ROOT/'protocol.json'),split=split,groups=groups,
            selection=selection,tools_sha256=json.loads((ROOT/'tools_execution.json').read_text())['tools_sha256'],
            provenance=snapshot(output,protocol['model'])))
        import torch
        from .model import HFPolicy
        torch.manual_seed(protocol['seed']);torch.set_num_threads(4)
        policy=HFPolicy(protocol['model'],max_pixels=protocol['max_pixels'],max_new_tokens=protocol['max_new_tokens'],adapter=str(Path(protocol['training_run'])/'adapter'))
        for group in groups:
            with (output/(group+'.jsonl')).open('x') as stream:
                for i,item in enumerate(sorted(subset,key=lambda r:r['sample_id'])):
                    payload=request(item,group,tools[item['sample_id']]);torch.cuda.reset_peak_memory_stats()
                    raw=policy.generate([payload['image']],payload['prompt']);answer,reason=parse(raw['text'],group)
                    record=dict(sample_id=item['sample_id'],split=item['split'],group=group,image_path=payload['image'],image_sha256=sha256(payload['image']),
                        prompt_sha256=hashlib.sha256(payload['prompt'].encode()).hexdigest(),raw=raw,semantic_answer=answer,reason=reason)
                    stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                    write_json(output/'status.json',dict(status='inference',group=group,records=i+1))
            print('COMPLETE',split,group,len(subset),flush=True)
        write_json(output/'status.json',dict(status='complete',groups=groups,questions=len(subset),records=len(subset)*len(groups)))
        write_json(index,dict(path=str(output),status='complete',config_sha256=sha256(output/'config.json')))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc)));write_json(index,dict(path=str(output),status='failed',error=repr(exc)));raise


def selection_metrics(gold,records):
    indexed={r['sample_id']:r for r in records}
    if len(indexed)!=len(records) or set(indexed)!={r['sample_id'] for r in gold}:raise ValueError('candidate coverage mismatch')
    counts=Counter();correct=Counter();pairs=defaultdict(list)
    for row in gold:
        pred=indexed[row['sample_id']];answer,reason=parse(pred['raw']['text'],pred['group'])
        if (answer,reason)!=(pred['semantic_answer'],pred['reason']):raise ValueError('cached parse changed')
        key=(row['frame'],row['semantic_answer']);counts[key]+=1;value=int(answer==row['semantic_answer']);correct[key]+=value;pairs[row['pair_id']].append(value)
    recalls={f+'_'+side:correct[(f,side)]/counts[(f,side)] for f in ('body','screen') for side in ('left','right')}
    return dict(pair_correct=sum(all(v) and len(v)==2 for v in pairs.values()),total_correct=sum(correct.values()),recalls=recalls,
        macro_recall=sum(recalls.values())/4,generated_tokens=sum(r['raw']['generated_tokens'] for r in records))


def choose(metrics,candidates,anchor,tolerance):
    eligible=[g for g in candidates if all(metrics[g]['recalls']['body_'+side]+1e-12>=metrics[anchor]['recalls']['body_'+side]-tolerance for side in ('left','right'))]
    if not eligible:raise ValueError('no eligible candidate; anchor must be included')
    def rank(g):
        m=metrics[g];return (m['pair_correct'],m['total_correct'],m['macro_recall'],-m['generated_tokens'],-GROUPS.index(g))
    return max(eligible,key=rank),eligible


def select():
    protocol=verify()
    if (ROOT/'selection.json').exists():raise FileExistsError('selection already frozen')
    index=json.loads((ROOT/'calibration_execution.json').read_text());run=Path(index['path'])
    status=json.loads((run/'status.json').read_text())
    if index['status']!='complete' or status!=dict(status='complete',groups=list(GROUPS),questions=106,records=106*len(GROUPS)):raise ValueError('calibration incomplete')
    gold=gold_rows('calibration');metrics={};raw_hashes={}
    for group in GROUPS:
        file=run/(group+'.jsonl');metrics[group]=selection_metrics(gold,read_jsonl(file));raw_hashes[group]=sha256(file)
    spec=protocol['selection'];winners={};eligible={}
    for kind,candidates,anchor in [('reviewed',spec['reviewed_candidates'],spec['reviewed_anchor']),('deployable',spec['deployable_candidates'],spec['deployable_anchor']),('no_tool',spec['no_tool_candidates'],'C0')]:
        winners[kind],eligible[kind]=choose(metrics,candidates,anchor,spec['body_recall_tolerance'])
    groups={'C0','CR','CT',*winners.values()}
    for group in list(groups):
        if group.endswith('R'):groups.add(group[0]+'T')
        elif group.endswith('T'):groups.add(group[0]+'R')
    write_json(ROOT/'selection.json',dict(protocol_sha256=sha256(ROOT/'protocol.json'),calibration_run=str(run),raw_sha256=raw_hashes,
        metrics=metrics,eligible=eligible,winners=winners,dev_groups=[g for g in GROUPS if g in groups],
        frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scope='Selection reads53 train-reserve pairs only; no dev predictions read',evidence_verified=False))
    print(json.dumps(winners))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','verify','tools','calibration','select','dev']);args=parser.parse_args()
    if args.action=='prepare':print(json.dumps(prepare(),ensure_ascii=False))
    elif args.action=='verify':print(bool(verify()))
    elif args.action=='tools':compute_tools()
    elif args.action=='select':select()
    else:infer(args.action)
