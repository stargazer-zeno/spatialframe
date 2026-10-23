"""Freeze v1 resources and resolve real V3 caches by pixels/query identity.

Used by visual_agent_run and visual_agent_training. Reads accepted source files
without rewriting them; writes task-local protocol, inputs and train-only labels.
"""
from collections import Counter
import json
import os
from pathlib import Path
import random
import time
from .io import sha256, read_jsonl, write_json, write_jsonl
from .visual_questions import load, execution_key
from .visual_sft_eval import checkpoint_identity
from .visual_agent_dialogue import INSTRUCTION, C0_CONSTRAINT, FINAL_INSTRUCTION, weights, first_turn, tool_history, answer

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'artifacts/visual_agent_sft_v1'
SOURCE=Path('/root/nas/spatialframe_tasks/visual-assistance-prep')
QUESTIONS=SOURCE/'data/annotations/visual_questions_v2/revisions/user_confirmed_20261023'


def protocol():
    p=json.loads((ART/'protocol.json').read_text())
    for name,digest in p['frozen_sources'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('frozen source changed: '+name)
    for name,digest in p['files'].items():
        if sha256(name)!=digest:raise ValueError('resource changed: '+name)
    return p


class Cache:
    """Lazy dispatch takes only current image and question, never sample IDs."""
    def __init__(self,p):
        self.p=p;self.backend=p['backend'];self.checked={}
    def __call__(self,image,question):
        tick=time.perf_counter()
        key=execution_key(dict(image_sha256=sha256(image),question=question),self.backend)
        expected=self.p['cache'][key]
        path=Path(expected['path'])
        if key not in self.checked:
            if sha256(path)!=expected['sha256']:raise ValueError('changed tool cache')
            saved=json.loads(path.read_text())
            if saved['key']!=key or saved['backend']!=self.backend:raise ValueError('cache backend mismatch')
            if execution_key(dict(image_sha256=saved['image_sha256'],question=saved['executed_question']),self.backend)!=key:
                raise ValueError('cache input identity mismatch')
            view=saved['views']['V3'];vp=(SOURCE/view['image']).resolve()
            if sha256(vp)!=view['image_sha256']:raise ValueError('V3 pixels changed')
            self.checked[key]=(saved,vp)
        saved,vp=self.checked[key];t=saved['tool'];v=saved['views']['V3']
        status='ok' if t['status']=='ok' and not v['fallback'] else 'unavailable'
        return dict(status=status,view_path=str(vp) if status=='ok' else None,
            view_sha256=v['image_sha256'] if status=='ok' else None,
            failure_kind=v.get('failure_kind') or t.get('failure_kind'),
            execution_mode='cache_replay',execution_key=key,execution_sha256=expected['sha256'],
            historical_backend_calls=t['tool_calls'],historical_backend_seconds=t['elapsed_seconds'],
            current_backend_calls=0,cache_hits=1,dispatch_seconds=time.perf_counter()-tick)


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('frozen protocol exists')
    cwd=Path.cwd()
    try:
        os.chdir(SOURCE);manifest,rows=load(QUESTIONS)
    finally:os.chdir(cwd)
    if Counter(r['split'] for r in rows)!=dict(old_train=640,new_train=640,calibration=106,old_dev=200,new_eval=184):
        raise ValueError('wrong split counts')
    if not all(r['accepted'] for r in rows):raise ValueError('unaccepted data')
    mapping=SOURCE/'artifacts/visual_sft_v1/model_index.json'
    models=json.loads(mapping.read_text());initial=models['models']['V640']
    identity=checkpoint_identity(initial['adapter'])
    for name,digest in identity['sha256'].items():
        if initial['adapter_sha256']['adapter/'+name]!=digest:raise ValueError('wrong V640')
    parent=SOURCE/'artifacts/visual_questions_v2/revisions/user_confirmed_20261023/training/protocol.json'
    old=json.loads(parent.read_text())
    if json.loads((Path(old['model'])/'.spatialframe-download.json').read_text())!=old['model_download']:
        raise ValueError('base manifest changed')
    views=SOURCE/'artifacts/visual_questions_v2/revisions/user_confirmed_20261023/all_question_views.jsonl'
    records=read_jsonl(views);cache={}
    for r in records:
        cache[r['execution_key']]=dict(path=str(SOURCE/r['execution_file']),sha256=r['execution_sha256'])
    p={k:old[k] for k in ('model','model_download','seed','micro_batch','gradient_accumulation','warmup_steps',
        'weight_decay','betas','eps','amsgrad','clip_norm','attention','max_pixels','lora_rank','lora_alpha','lora_dropout')}
    p.update(version='visual_agent_sft_v1',initial_adapter=identity,initial_trainable_sha256=initial['final_trainable_sha256'],
        learning_rate=5e-5,epochs=1,optimizer_steps=320,max_context_tokens=8192,max_images_per_example=2,
        max_new_tokens=256,max_decision_tokens=32,do_sample=False,enable_thinking=False,
        backend=manifest['backend'],cache=cache,questions=str(QUESTIONS),resource_root=str(SOURCE),
        instruction=INSTRUCTION,c0_constraint=C0_CONSTRAINT,final_instruction=FINAL_INSTRUCTION,
        action_rule='Call iff available AND FIXED correct AND C0 wrong; otherwise direct; format failures wrong',
        weight_rule='call=min(4,max(1,Nd/Nc)); normalize decision mean to1; B=1; Nc=0 all1',
        forced_c0='Same action/answer schema, added prohibition sentence, 256 tokens versus dynamic first32',
        forced_fixed='Canonical forced locate is masked history; same builder as dynamic after strict parsing',
        smoke_selection='First two train questions with available cache and first two with unavailable cache, no labels',
        evidence_verified=False,resume_supported=False,
        files={str(f):sha256(f) for f in (mapping,parent,views,QUESTIONS/'manifest.json',QUESTIONS/'inputs.jsonl',QUESTIONS/'supervision.jsonl')},
        frozen_sources={str(f.relative_to(ROOT)):sha256(f) for f in [ROOT/'src/mirrorframe'/(n+'.py') for n in ('visual_agent_data','visual_agent_dialogue','visual_agent_training','visual_agent_run','trajectory_dialogue','trajectory_policy','model','visual_training','query_repair_v3','fixed_tools','visual_assistance','visual_questions','io','provenance','visual_sft_eval')]})
    provider=Cache(p);images={};smoke=[];counts=Counter()
    for r in rows:
        path=(SOURCE/r['image']).resolve()
        if str(path) not in images:images[str(path)]=sha256(path)
        if images[str(path)]!=r['image_sha256']:raise ValueError('image mismatch')
        r['image']=str(path)
        t=provider(r['image'],r['question'])
        if r['split'] in ('old_train','new_train') and counts[t['status']]<2:
            smoke.append(r['question_id']);counts[t['status']]+=1
    if counts!=dict(ok=2,unavailable=2):raise ValueError('natural smoke coverage missing')
    p['smoke_ids']=smoke;p['images']=images
    write_jsonl(ART/'inputs.jsonl',rows)
    p['files'][str(ART/'inputs.jsonl')]=sha256(ART/'inputs.jsonl')
    write_json(ART/'protocol.json',p)
    return p


def build_training(teacher,output):
    p=protocol();items=[r for r in read_jsonl(ART/'inputs.jsonl') if r['split'] in ('old_train','new_train')]
    raw=read_jsonl(Path(teacher)/'raw.jsonl');indexed={(r['question_id'],r['mode']):r for r in raw}
    if len(raw)!=2560 or len(indexed)!=2560 or set(indexed)!={(r['question_id'],m) for r in items for m in ('C0','FIXED')}:
        raise ValueError('teacher denominator mismatch')
    state=json.loads((Path(teacher)/'status.json').read_text())
    if state['status']!='complete' or state['raw_sha256']!=sha256(Path(teacher)/'raw.jsonl'):raise ValueError('incomplete teacher')
    config=json.loads((Path(teacher)/'config.json').read_text())
    if config['action']!='teacher' or config['adapter']!=p['initial_adapter'] or config['loaded_lora_sha256']!=p['initial_trainable_sha256'] or config['protocol_sha256']!=sha256(ART/'protocol.json'):
        raise ValueError('teacher model/protocol identity mismatch')
    provider=Cache(p)
    for item in items:
        for mode in ('C0','FIXED'):
            r=indexed[item['question_id'],mode]
            if r['question_version']!=item['question_version'] or r['image_sha256']!=item['image_sha256']:raise ValueError('teacher question mismatch')
            expected=[first_turn(item['image'],item['question'],direct=True)] if mode=='C0' else tool_history(item['image'],item['question'],provider(item['image'],item['question']))
            if len(r['turns'])!=1 or r['turns'][0]['history']!=expected:raise ValueError('teacher dialogue mismatch')
    labels={r['question_id']:r for r in read_jsonl(QUESTIONS/'supervision.jsonl')}
    stats=Counter();examples=[];nc=0
    for item in items:
        qid=item['question_id'];gold=labels[qid]
        if not gold['accepted'] or gold['question_version']!=item['question_version']:raise ValueError('invalid train label')
        target=dict(action='answer',semantic_answer=gold['semantic_answer'])
        a=indexed[qid,'C0'];b=indexed[qid,'FIXED'];tool=b['tool']
        aa,ae=answer(a['turns'][-1]['raw']['text']);ba,be=answer(b['turns'][-1]['raw']['text'])
        direct=aa==gold['semantic_answer'];fixed=ba==gold['semantic_answer']
        call=tool['status']=='ok' and fixed and not direct;nc+=int(call)
        stats[f'direct_{int(direct)}_fixed_{int(fixed)}']+=1
        stats['unavailable']+=int(tool['status']!='ok');stats['c0_format_failure']+=int(ae is not None);stats['fixed_format_failure']+=int(be is not None)
        common={k:item[k] for k in ('question_id','pair_id','source_group','split')}
        common.update(label_origin=gold['label_origin'],evidence_verified=False)
        examples.extend([dict(common,task='decision',call=call,history=[first_turn(item['image'],item['question'])],
            target=dict(action='locate') if call else target),dict(common,task='tool_answer',call=False,
            history=tool_history(item['image'],item['question'],tool),target=target)])
    w=weights(nc,1280-nc)
    for r in examples:r['weight']=w['tool_answer'] if r['task']=='tool_answer' else w['call' if r['call'] else 'direct']
    random.Random(p['seed']).shuffle(examples)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'examples.jsonl',examples)
    write_json(output/'opportunities.json',dict(counts=dict(stats),Nc=nc,Nd=1280-nc,weights=w,
        teacher_sha256=sha256(Path(teacher)/'raw.jsonl'),examples_sha256=sha256(output/'examples.jsonl'),
        seed=p['seed'],supervised_rounds=2560,evidence_verified=False))
