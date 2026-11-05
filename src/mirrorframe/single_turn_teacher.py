"""Build matched single-turn V3 action teachers from public images/questions.

Usage: python -m mirrorframe.single_turn_teacher prepare|run|build --output RUN
[--smoke]. Frozen train-only cohorts feed real V640 D/T/O/decision generation;
build alone reads gold to create matched supervised slots. No inference resume.
"""
import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path
from PIL import Image
from .io import read_jsonl, write_json, write_jsonl, sha256
from .pipeline_resources import ROOT, ART as INPUTS, Replay
from .agent_teacher_v2 import read_protocol
from .relational_tool_probe import sample_sources, PROMPT, history as final_history
from .relational_grounding import canvas
from .visual_agent_dialogue import answer
from .trajectory_dialogue import parse_action

ART = ROOT/'artifacts/single_turn_teacher_v1'
SEED = 20261106
CONDITIONS = ('D', 'T', 'O', 'A')
DECISION_PROMPT = PROMPT.replace(
    '只返回一个JSON对象，action只能为answer，semantic_answer只能为left、right或unknown。',
    '可以直接回答，也可以调用一次自动定位工具查看附加图后再回答。'
    '只返回一个JSON对象：调用工具用{"action":"locate"}；'
    '回答用{"action":"answer","semantic_answer":"left或right或unknown"}。')


def decision_history(item):
    """Public whitelist: metadata, labels and paths never enter textual input."""
    return [dict(role='user', content=[dict(type='image', image=item['image']),
        dict(type='text', text=DECISION_PROMPT+item['question'])])]


def opportunities(d, t, o, gold, status):
    """Gold is allowed only in offline supervision; format repairs are excluded."""
    valid = d in ('left', 'right') and t in ('left', 'right') and o in ('left', 'right')
    call = valid and status == 'ok' and d != gold and t == gold and o != gold
    return dict(call=call, active=call or d == gold,
                correction=valid and status == 'ok' and d != gold and t == gold,
                harm=d == gold and t != gold)


def prepare():
    if (ART/'protocol.json').exists():
        raise FileExistsError('already frozen')
    p=read_protocol();items=read_jsonl(INPUTS/'inputs.jsonl')
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    excluded=set()
    for folder in ('tool_interface_repair_v1','tool_response_bias_v1','relational_tool_probe_v2'):
        for name in ('selection.jsonl','smoke.jsonl'):
            path=ROOT/'artifacts'/folder/name
            if path.exists():excluded.update(r['source_group'] for r in read_jsonl(path))
    selected=sample_sources(items,labels,excluded,32,SEED,'teacher')
    excluded.update(r['source_group'] for r in selected)
    smoke=sample_sources(items,labels,excluded,1,SEED+1,'smoke')
    for key in ('source_group','image_sha256','pair_id'):
        a={r[key] for r in selected};b={r[key] for r in smoke}
        held={r[key] for r in items if r['split'] not in ('old_train','new_train')}
        if a&b or (a|b)&held:raise ValueError('source leakage')
    ART.mkdir(exist_ok=True)
    provider=Replay(p);bindings=[]
    for row in selected+smoke:
        label=labels[row['question_id']]
        if not label['accepted'] or label['question_version']!=row['question_version']:
            raise ValueError('invalid supervision identity')
        if sha256(row['image'])!=row['image_sha256']:raise ValueError('image changed')
        bindings.append(dict(question_id=row['question_id'],tool=provider(row['image'],row['question'])))
    for name,rows in [('selection',selected),('smoke',smoke),('bindings',bindings),
                      ('labels',[labels[r['question_id']] for r in selected+smoke])]:
        write_jsonl(ART/(name+'.jsonl'),rows)
    sources=['single_turn_teacher.py','relational_tool_probe.py','relational_grounding.py']
    write_json(ART/'protocol.json',dict(version='single_turn_teacher_v1',seed=SEED,
        files={name:sha256(ART/name) for name in ('selection.jsonl','smoke.jsonl','bindings.jsonl','labels.jsonl')},
        sources={name:sha256(ROOT/'src/mirrorframe'/name) for name in sources},
        adapter=p['initial_adapter'],decision_prompt=DECISION_PROMPT,final_prompt=PROMPT,
        conditions=CONDITIONS,teacher_questions=256,smoke_questions=8,
        parent_protocol_sha256=sha256(ROOT/'artifacts/agent_teacher_v2/protocol.json'),
        controls='D and A identical first-decision prompt; D forced-answer prefix; T and O identical compact single-user final prompt, own V3 availability and 512x512 letterbox; O unmarked original',
        inference='greedy, 256 final tokens / 32 decision tokens, max_pixels262144, context8192',
        selection='32 sources per upper/lower x body gold left/right, seed20261106, exclude prior diagnostic cohorts; historically exposed train only',
        supervision='call iff valid D wrong, T correct, O wrong and V3 ok; direct iff D correct; remaining decisions masked; all final answers supervised identically; four matched copies of each positive-call pair, one of others',
        next_stage_gate='at least one strict visual call opportunity; developmental matched SFT permitted without significance or both-side gate; report side imbalance and no RL-readiness claim',
        future_rl_gate='same-init matched-control and own-direct dynamic benefit on frozen calibration, real autonomous online calls, exact sampling logprobs and reward, nonzero update and save/reload; no call bonus',
        evidence_verified=False,resume_supported=False))
    return dict(status='frozen',questions=256,smoke=8,protocol_sha256=sha256(ART/'protocol.json'))


def frozen():
    p=read_protocol();f=json.loads((ART/'protocol.json').read_text())
    for name,digest in f['files'].items():
        if sha256(ART/name)!=digest:raise ValueError('changed '+name)
    for name,digest in f['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/name)!=digest:raise ValueError('changed '+name)
    return p,f


def run(output,smoke=False):
    from .pipeline_v1 import available_gpu, load_policy, FORCED_PREFIX
    from .pipeline_training import named_hash
    from .visual_training import claim_gpu
    from .visual_sft_eval import checkpoint_identity
    from .provenance import snapshot
    p,f=frozen()
    if checkpoint_identity(p['initial_adapter']['path'])!=f['adapter']:raise ValueError('adapter changed')
    gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    items=read_jsonl(ART/('smoke.jsonl' if smoke else 'selection.jsonl'))
    bindings={r['question_id']:r['tool'] for r in read_jsonl(ART/'bindings.jsonl')}
    config=dict(host=os.uname().nodename,pid=os.getpid(),gpu=gpu,smoke=smoke,
        protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        command=__import__('sys').argv,python=__import__('sys').executable,provenance=snapshot(out,p['model']))
    write_json(out/'config.json',config);count=0
    try:
        policy=load_policy(p,p['initial_adapter']['path'])
        loaded=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if loaded!=p['initial_trainable_sha256']:raise ValueError('loaded weights mismatch')
        config['loaded_lora_sha256']=loaded;write_json(out/'config.json',config)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('input changed')
                tool=bindings[item['question_id']];status=tool['status'];views={}
                if status=='ok':
                    if sha256(tool['view_path'])!=tool['view_sha256']:raise ValueError('V3 changed')
                    for condition,source in [('T',tool['view_path']),('O',item['image'])]:
                        dest=out/'views'/(item['question_id']+'_'+condition+'.png');dest.parent.mkdir(exist_ok=True)
                        with Image.open(source) as im:canvas(im).save(dest)
                        views[condition]=str(dest)
                seen={}
                for condition in CONDITIONS:
                    h=decision_history(item) if condition in ('D','A') else final_history(item,'V3',views.get(condition),status)
                    prefix='' if condition=='A' else FORCED_PREFIX
                    reuse=condition=='O' and status=='unavailable'
                    raw=copy.deepcopy(seen['T']) if reuse else policy.generate(h,32 if condition=='A' else 256,prefix)
                    seen[condition]=raw;action,error=parse_action(raw['text'])
                    pred=action.get('semantic_answer') if action else None
                    record=dict(question_id=item['question_id'],condition=condition,history=h,raw=raw,
                        semantic_answer=pred,action=action,reason=error,tool_status=status,
                        reuse_of='T' if reuse else None,tool_execution='historical_exact_replay' if condition in ('T','O') else None,
                        images=[dict(path=x['image'],sha256=sha256(x['image'])) for x in h[0]['content'] if x['type']=='image'],evidence_verified=False)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=len(items)*4))
        write_json(out/'status.json',dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise
    return str(out)


def build(output):
    """Create auditable matched slots only after complete immutable teacher raw."""
    from collections import Counter
    p,f=frozen();out=Path(output).resolve()
    cfg=json.loads((out/'config.json').read_text());status=json.loads((out/'status.json').read_text())
    if cfg['smoke'] or status['status']!='complete' or status['raw_sha256']!=sha256(out/'raw.jsonl'):
        raise ValueError('not a complete formal teacher')
    if cfg['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('protocol mismatch')
    rows=read_jsonl(out/'raw.jsonl');items=read_jsonl(ART/'selection.jsonl')
    expected={(r['question_id'],c) for r in items for c in CONDITIONS}
    by={(r['question_id'],r['condition']):r for r in rows}
    if len(rows)!=len(expected) or set(by)!=expected:raise ValueError('incomplete/duplicate teacher')
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(ART/'labels.jsonl')}
    datasets={arm:[] for arm in ('Control','Agent')};ops=[];counts=Counter();scores=Counter()
    for item in items:
        q=item['question_id'];records={c:by[q,c] for c in CONDITIONS}
        for c,r in records.items():
            action,error=parse_action(r['raw']['text'])
            if action!=r['action'] or error!=r['reason']:raise ValueError('parse mismatch')
            scores[c]+=int(action is not None and action.get('semantic_answer')==labels[q])
        d,t,o=[records[c]['semantic_answer'] for c in ('D','T','O')]
        op=opportunities(d,t,o,labels[q],records['T']['tool_status']);counts.update(k for k,v in op.items() if v)
        ops.append(dict(question_id=q,frame=item['frame'],gold=labels[q],**op))
        target=dict(action='answer',semantic_answer=labels[q])
        for repeat in range(4 if op['call'] else 1):
            for arm in datasets:
                base=dict(question_id=q,pair_id=item['pair_id'],split=item['split'],repeat=repeat,call=op['call'])
                datasets[arm].append(dict(base,task='decision',history=records['D']['history'],active=op['active'],weight=int(op['active']),target=dict(action='locate') if arm=='Agent' and op['call'] else target))
                datasets[arm].append(dict(base,task='tool_answer',history=records['T']['history'],active=True,weight=1,target=target))
    for a,b in zip(datasets['Control'],datasets['Agent']):
        if {k:v for k,v in a.items() if k!='target'}!={k:v for k,v in b.items() if k!='target'}:raise ValueError('unmatched slots')
        if (a['target']!=b['target'])!=(a['task']=='decision' and a['call']):raise ValueError('invalid target difference')
    dest=ART/'dataset';dest.mkdir(exist_ok=False)
    for arm,data in datasets.items():write_jsonl(dest/(arm+'.jsonl'),data)
    write_jsonl(dest/'opportunities.jsonl',ops)
    pairs={}
    for c in CONDITIONS:
        groups={}
        for item in items:groups.setdefault(item['pair_id'],[]).append(by[item['question_id'],c]['semantic_answer']==labels[item['question_id']])
        pairs[c]=sum(all(v) for v in groups.values())
    result=dict(status='complete',teacher_run=str(out),raw_sha256=sha256(out/'raw.jsonl'),counts=dict(counts),correct=dict(scores),paired_correct=pairs,
        questions=len(items),pairs=len(items)//2,slots_per_arm=len(datasets['Agent']),
        positive_sides=dict(Counter(r['gold'] for r in ops if r['call'])),
        baseline_locate=sum(by[i['question_id'],'A']['action']==dict(action='locate') for i in items),
        training_gate=counts['call']>0,actual_training=False,rl_ready=False,
        datasets={arm:sha256(dest/(arm+'.jsonl')) for arm in datasets},evidence_verified=False)
    write_json(dest/'manifest.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','build']);parser.add_argument('--output');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.action!='prepare' and not args.output:parser.error('--output required')
    print(json.dumps(prepare() if args.action=='prepare' else run(args.output,args.smoke) if args.action=='run' else build(args.output),ensure_ascii=False))


if __name__=='__main__':main()
