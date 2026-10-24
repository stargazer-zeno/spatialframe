"""Versioned single-V3 resources and exact-question replay manifest.

Called by pipeline_v1 prepare and runtime. Read-only historical resources are
validated and mapped explicitly; outputs are task-local protocol and manifests.
"""
import json
import random
from collections import Counter
from pathlib import Path
from .io import sha256, read_jsonl, write_json, write_jsonl
from .visual_questions import digest, execution_key
from .visual_agent_data import Cache
from .query_repair_v3 import adapt

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/visual_agent_rl_v1'
PARENT = Path('/root/nas/spatialframe_tasks/visual-agent-sft-v1')
ENV = '/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python'
SEED = 20260920


def exact_key(image_sha, question, backend):
    return digest(dict(image_sha256=image_sha, question=question, backend=backend))


def read_protocol():
    p = json.loads((ART/'protocol.json').read_text())
    for path, expected in p['identities'].items():
        if sha256(path) != expected:
            raise ValueError('changed frozen input: '+path)
    for name, expected in p['backend']['source_sha256'].items():
        if sha256(ROOT/'src/mirrorframe'/name) != expected:
            raise ValueError('changed frozen backend: '+name)
    return p


def prepare():
    if (ART/'protocol.json').exists():
        raise FileExistsError('protocol already registered')
    old = json.loads((PARENT/'artifacts/visual_agent_sft_v1/protocol.json').read_text())
    models = json.loads((PARENT/'artifacts/visual_agent_sft_v1/model_index.json').read_text())
    for name, expected in old['frozen_sources'].items():
        if sha256(ROOT/name) != expected:
            raise ValueError('historical core changed: '+name)
    for path, expected in old['files'].items():
        if sha256(path) != expected:
            raise ValueError('historical input changed: '+path)
    for name, expected in models['Agent']['sha256'].items():
        if sha256(Path(models['Agent']['path'])/name) != expected:
            raise ValueError('Agent weights changed')
    items = read_jsonl(PARENT/'artifacts/visual_agent_sft_v1/inputs.jsonl')
    if Counter(r['split'] for r in items) != dict(old_train=640,new_train=640,calibration=106,old_dev=200,new_eval=184):
        raise ValueError('split mismatch')
    checked = set()
    replay = {}
    for r in items:
        if r['image'] not in checked:
            if sha256(r['image']) != r['image_sha256']:
                raise ValueError('image changed')
            checked.add(r['image'])
        key = execution_key(r,old['backend'])
        entry = old['cache'][key]
        saved = json.loads(Path(entry['path']).read_text())
        if sha256(entry['path']) != entry['sha256'] or saved['backend'] != old['backend']:
            raise ValueError('cache identity changed')
        if adapt(r['question']) != adapt(saved['executed_question']):
            raise ValueError('historical backend query differs')
        replay[exact_key(r['image_sha256'],r['question'],old['backend'])] = dict(
            question=r['question'],image_sha256=r['image_sha256'],execution_key=key,
            historical_executed_question=saved['executed_question'],**entry)
    rng=random.Random(SEED)
    live=[]
    for split in ('old_train','new_train'):
        for frame in ('body','screen'):
            pool=sorted((r for r in items if r['split']==split and r['frame']==frame),key=lambda r:r['question_id'])
            live.extend(rng.sample(pool,8))
    rng.shuffle(live)
    order=[r['question_id'] for r in items if r['split'] in ('old_train','new_train')]
    random.Random(SEED).shuffle(order)
    dataset=PARENT/'artifacts/visual_agent_sft_v1/completed/dataset/examples.jsonl'
    labels=Path(old['questions'])/'supervision.jsonl'
    identities={str(f):sha256(f) for f in (PARENT/'artifacts/visual_agent_sft_v1/protocol.json',
        PARENT/'artifacts/visual_agent_sft_v1/model_index.json',dataset,labels)}
    ART.mkdir(parents=True,exist_ok=True)
    write_jsonl(ART/'inputs.jsonl',items)
    write_json(ART/'replay_manifest.json',replay)
    for f in (ART/'inputs.jsonl',ART/'replay_manifest.json'):
        identities[str(f)]=sha256(f)
    p=dict(version='single_v3_pipeline_v1',seed=SEED,model=old['model'],
        model_revision=models['base_revision'],initial_adapter=models['Agent'],
        initial_trainable_sha256=models['training']['final_trainable_sha256'],
        v640=models['initial'],backend=old['backend'],parent_protocol=str(PARENT/'artifacts/visual_agent_sft_v1/protocol.json'),
        dataset=str(dataset),labels=str(labels),identities=identities,environment_python=ENV,
        max_pixels=262144,max_new_tokens=256,max_decision_tokens=32,max_context_tokens=8192,
        live_ids=[r['question_id'] for r in live],live_order='alternate FIXED,DYNAMIC then DYNAMIC,FIXED by question index; same list all checkpoints',
        smoke_ids=[r['question_id'] for r in live[:4]],train_order=order,
        replay_rule='exact registered image SHA + verbatim question + backend; explicit frozen mapping to prior real execution with identical full adapt trace; no approximate lookup',
        history_rule='retain historical canonical locate as masked external second-turn context; score actual action tokens only in original first-turn context',
        rl=dict(algorithm='GRPO',implementation='project two-segment adaptation of original sequence-normalized clipped GRPO',
            questions_per_update=4,rollouts_per_question=4,question_visits=1280,max_rollouts=5120,max_updates=320,
            temperature=.8,top_p=1.,top_k=0,learning_rate=1e-6,warmup_steps=8,clip_epsilon=.2,beta=.02,
            advantage='per-question sample std (correction=1), epsilon1e-4; zero variance yields zero advantage; no resampling',
            loss='mean over16 trajectories of mean over actual generated action+answer tokens of -min(ratio*A,clip(ratio)*A)+beta*(exp(ref-current)-(ref-current)-1)',
            updates_per_rollout_group=1,reward='int(valid final left/right matches gold)-0.02*tool_requests',
            reference='separate frozen adapter loaded from the same Agent, never disabled adapter',
            tool_mode='explicit frozen replay; actual on-demand separately verified',
            sampling_logprob='temperature-scaled distribution, full vocabulary; EOS included; no re-tokenization'),
        sft=dict(learning_rate=1e-6,gradient_accumulation=8,seed=SEED,
            rounds=2560,order='repeat frozen existing order',
            budget='RL measured model workflow (rollout generation+old/reference scoring+policy backward/update), excluding model/tool load, CPU dispatch, file validation and saving; freeze seconds before evaluation',
            stop='nearest complete optimizer step using smoke seconds/step estimate; no retraining to correct discrepancy',
            scheduler='warmup8 then linear over precomputed ceil(RL budget/smoke seconds_per_step); clamp endpoint; actual stopping uses wall budget'),
        lora=dict(r=8,alpha=16,dropout=0),optimizer=dict(weight_decay=.01,betas=[.9,.999],eps=1e-8,clip_norm=1.),
        evaluation=dict(modes=['C0_FORCED_ANSWER','FIXED','DYNAMIC'],questions=490,main_units=4410,v640_anchor=490,greedy=True,bootstrap=2000),
        resume_supported=False,evidence_verified=False)
    write_json(ART/'protocol.json',p)
    return dict(status='prepared',questions=len(items),images=len(checked),live=len(live),protocol_sha256=sha256(ART/'protocol.json'))


class Replay:
    """Exact public-input lookup, then validated historical automatic observation."""
    def __init__(self,p):
        self.p=p
        self.entries=json.loads((ART/'replay_manifest.json').read_text())
        self.legacy=Cache(json.loads(Path(p['parent_protocol']).read_text()))
    def __call__(self,image,question):
        key=exact_key(sha256(image),question,self.p['backend'])
        if key not in self.entries:
            return dict(status='unavailable',view_path=None,view_sha256=None,failure_kind='cache_miss',
                execution_mode='cache_replay',exact_key=key,current_backend_calls=0,current_backend_seconds=0,
                historical_backend_calls=0,historical_backend_seconds=0,cache_hits=0,dispatch_seconds=0.)
        entry=self.entries[key]
        value=self.legacy(image,question)
        if value['execution_key']!=entry['execution_key'] or value['execution_sha256']!=entry['sha256']:
            raise ValueError('replay mapping mismatch')
        value.update(exact_key=key,historical_executed_question=entry['historical_executed_question'])
        return value
