"""Bounded, train-only repair experiment for response-interface bias.

Usage: python -m mirrorframe.tool_interface_repair prepare|run --output DIR
[--smoke]. Reads existing V640 and exact V3 replay; writes frozen disjoint train
cohorts and eight matched conditions with untouched generation/input records.
Gold is read only in preparation/scoring, never by history construction or run.
"""
import argparse
import copy
import json
import os
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from .io import read_jsonl, write_json, write_jsonl, sha256
from .pipeline_resources import ROOT, ART as INPUTS, Replay
from .agent_teacher_v2 import read_protocol
from .visual_agent_dialogue import first_turn, tool_history, answer

ART = ROOT / 'artifacts/tool_interface_repair_v1'
OLD = ROOT / 'artifacts/tool_response_bias_v1'
SEED = 20261104
CONDITIONS = ('OLD_D', 'OLD_T', 'CLEAN_D', 'CLEAN_T', 'CLEAN_O',
              'GROUND_D', 'GROUND_T', 'GROUND_O')
CLEAN = ('按当前问题判断身体自身左右或画面左右。可以直接回答，或请求一次自动视觉辅助。'
         '辅助图中橙框为自动预测目标，蓝框为自动预测人物，绿点为匿名关节点，不编码身体左右。'
         '自动观察可能错误或不可用。只返回一个JSON对象，不要解释或代码围栏。'
         'action只能为answer或locate；回答时semantic_answer只能为left、right或unknown。\n')
GROUND = ('判断时先根据问题定位所指人物和部位。画面左右比较目标中心与问题指定的人物中点的水平位置；'
          '身体左右依据该人物自身朝向和肢体连接关系判断，不能把画面位置直接当作身体侧别。'
          '如果辅助框指向其他人物或其他部位，不要据该框决定答案，应回到原图判断。\n')
FINAL = ('工具调用已结束，不得再次调用。结合原图、当前问题和实际返回回答。'
         '只输出answer动作的JSON对象，semantic_answer只能为left、right或unknown。')


def choose_validation(items, labels, excluded):
    """Freeze 16 sources/part/body-side stratum without using predictions."""
    groups = defaultdict(list)
    for row in items:
        if row['split'] in ('old_train', 'new_train'):
            groups[row['source_group']].append(row)
    pools = defaultdict(list)
    for key, rows in groups.items():
        if key in excluded:
            continue
        if len(rows) != 2 or {r['frame'] for r in rows} != {'body', 'screen'}:
            raise ValueError('source pair incomplete')
        body = next(r for r in rows if r['frame'] == 'body')
        pools[(body['part'], labels[body['question_id']]['semantic_answer'])].append(key)
    rng = random.Random(SEED)
    selected = []
    counts = {}
    for part in ('upper', 'lower'):
        for side in ('left', 'right'):
            pool = sorted(pools[part, side]); counts[part+'/'+side] = len(pool)
            if len(pool) < 16:
                raise ValueError('insufficient disjoint validation stratum')
            selected.extend(rng.sample(pool, 16))
    rows = [dict(r, cohort='validation') for key in selected
            for r in sorted(groups[key], key=lambda x: x['frame'])]
    return rows, counts


def history(item, tool, condition, control=None):
    """Public image/question/tool only; all new answer paths share a prefix."""
    if condition not in CONDITIONS:
        raise ValueError('unknown condition')
    if condition == 'OLD_D':
        return [first_turn(item['image'], item['question'], direct=True)]
    if condition == 'OLD_T':
        return tool_history(item['image'], item['question'], tool)
    family, mode = condition.split('_')
    instruction = CLEAN + (GROUND if family == 'GROUND' else '')
    if mode == 'D':
        instruction += '本次固定直接回答，禁止调用工具。\n'
    h = [dict(role='user', content=[dict(type='image', image=item['image']),
         dict(type='text', text=instruction+'当前问题：'+item['question'])])]
    if mode == 'D':
        return h
    if tool['status'] not in ('ok', 'unavailable'):
        raise ValueError('nonterminal tool state')
    content = []
    if tool['status'] == 'ok':
        path = control if mode == 'O' else tool['view_path']
        if not path:
            raise ValueError('missing observation/control image')
        content.append(dict(type='image', image=str(path)))
    content.append(dict(type='text', text=json.dumps(dict(status=tool['status']))+'\n'+FINAL))
    return h + [dict(role='assistant', content='{"action":"locate"}'),
                dict(role='tool', content=content)]


def prepare():
    from PIL import Image
    if (ART/'protocol.json').exists():
        raise FileExistsError('protocol already frozen')
    p = read_protocol()
    all_items = read_jsonl(INPUTS/'inputs.jsonl')
    labels = {r['question_id']: r for r in read_jsonl(p['labels'])}
    pilot = [dict(r, cohort='pilot') for r in read_jsonl(OLD/'selection.jsonl')]
    excluded = {r['source_group'] for r in pilot+read_jsonl(OLD/'smoke.jsonl')}
    validation, pools = choose_validation(all_items, labels, excluded)
    selected = pilot+validation
    groups = defaultdict(list)
    used = excluded | {r['source_group'] for r in validation}
    for r in all_items:
        if r['split'] in ('old_train', 'new_train') and r['source_group'] not in used:
            groups[r['source_group']].append(r)
    provider = Replay(p)
    smoke = []
    for state in ('ok', 'unavailable'):
        for key in sorted(groups):
            rows = groups[key]
            if key not in {r['source_group'] for r in smoke} and provider(rows[0]['image'], rows[0]['question'])['status'] == state:
                smoke.extend(dict(r, cohort='smoke') for r in sorted(rows, key=lambda x:x['frame']))
                break
    if len(smoke) != 4:
        raise ValueError('smoke requires ok/unavailable source pairs')
    for k in ('source_group', 'pair_id', 'image_sha256'):
        cohorts = [{r[k] for r in rows} for rows in (pilot, validation, smoke)]
        if any(cohorts[i] & cohorts[j] for i in range(3) for j in range(i)):
            raise ValueError('cohort identity overlap: '+k)
        eval_ids = {r[k] for r in all_items if r['split'] in ('calibration','old_dev','new_eval')}
        if set.union(*cohorts) & eval_ids:
            raise ValueError('evaluation contamination: '+k)
    ART.mkdir(exist_ok=True)
    bindings = []
    for r in selected+smoke:
        label = labels[r['question_id']]
        if not label['accepted'] or label['question_version'] != r['question_version'] or sha256(r['image']) != r['image_sha256']:
            raise ValueError('input identity')
        tool = provider(r['image'], r['question']); control = None
        if tool['status'] == 'ok':
            if sha256(tool['view_path']) != tool['view_sha256']:
                raise ValueError('observation identity')
            with Image.open(tool['view_path']) as image: size = image.size
            dest = ART/'controls'/(r['question_id']+'.png');dest.parent.mkdir(exist_ok=True)
            with Image.open(r['image']) as image:
                image.convert('RGB').resize(size, Image.Resampling.LANCZOS).save(dest)
            control = dict(path=str(dest), sha256=sha256(dest), size=list(size),
                           role='artificial_unmarked_copy_not_tool_output',transform='RGB/LANCZOS to V3 size; PNG')
        bindings.append(dict(question_id=r['question_id'], tool=tool, control=control))
    write_jsonl(ART/'selection.jsonl',selected); write_jsonl(ART/'smoke.jsonl',smoke)
    write_jsonl(ART/'labels.jsonl',[labels[r['question_id']] for r in selected+smoke])
    write_jsonl(ART/'bindings.jsonl',bindings)
    write_json(ART/'protocol.json',dict(version='tool_interface_repair_v1',seed=SEED,conditions=CONDITIONS,
        prompts=dict(clean=CLEAN,ground=GROUND,final=FINAL),adapter=p['initial_adapter'],
        files={f:sha256(ART/f) for f in ('selection.jsonl','smoke.jsonl','labels.jsonl','bindings.jsonl')},
        source_sha256=sha256(Path(__file__)),parent_protocol_sha256=sha256(OLD/'protocol.json'),
        counts=dict(pilot_questions=128,validation_questions=128,smoke_questions=4),validation_pools=pools,
        generation=dict(do_sample=False,max_pixels=262144,max_new_tokens=256,max_context_tokens=8192),
        comparisons=[['CLEAN_T','CLEAN_D'],['CLEAN_T','CLEAN_O'],['GROUND_T','GROUND_D'],['GROUND_T','GROUND_O'],
                     ['CLEAN_D','OLD_D'],['GROUND_D','OLD_D'],['CLEAN_T','OLD_T'],['GROUND_T','OLD_T']],
        gate='candidate, not Agent benefit: validation T pair_accuracy > own D and OLD_D, T correct > own D and OLD_D; tool-ok T correct > O; neither body-side recall below own D; report both candidates and all intervals. If none pass, no teacher/SFT/RL expansion.',
        selection_rule='if both pass, highest validation pair gain over own D, then single gain, then CLEAN; no further prompt search',
        bootstrap=dict(unit='source_group',replicates=2000,seed=20260920),
        constraints=['train only; no calibration/dev predictions','single V640 checkpoint','two fixed candidate bundles; no prompt tuning after run',
                     'old pilot exposed; validation unseen by this diagnostic but prior teacher training-pool exposure retained',
                     'manual audit is assistant review only, no corrected geometry/gold input','unavailable O exact T reuse, no invented tool observations'],
        status='frozen',evidence_verified=False))
    return dict(status='frozen',questions=256,smoke=4)


def run(output, smoke=False):
    from .pipeline_v1 import available_gpu,load_policy,FORCED_PREFIX
    from .visual_training import claim_gpu
    from .visual_sft_eval import checkpoint_identity
    from .provenance import snapshot
    p=read_protocol();f=json.loads((ART/'protocol.json').read_text())
    for name,digest in f['files'].items():
        if sha256(ART/name)!=digest:raise ValueError('frozen input changed '+name)
    if sha256(Path(__file__))!=f['source_sha256']:raise ValueError('frozen runner changed')
    if checkpoint_identity(p['initial_adapter']['path'])!=f['adapter']:raise ValueError('checkpoint changed')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    items=read_jsonl(ART/('smoke.jsonl' if smoke else 'selection.jsonl'))
    bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')}
    cfg=dict(host=os.uname().nodename,pid=os.getpid(),command=__import__('sys').argv,smoke=smoke,
             protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             adapter=f['adapter'],expected_records=len(items)*len(CONDITIONS),python=__import__('sys').executable,
             import_root=str(ROOT/'src'),resume_supported=False)
    write_json(out/'config.json',cfg);count=0
    try:
        cfg['gpu']=claim_gpu(available_gpu());cfg['provenance']=snapshot(out,p['model'])
        tick=time.perf_counter();policy=load_policy(p,p['initial_adapter']['path']);cfg['model_load_seconds']=time.perf_counter()-tick
        from .pipeline_training import named_hash
        cfg['loaded_lora_sha256']=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if cfg['loaded_lora_sha256']!=p['initial_trainable_sha256']:raise ValueError('V640 loaded identity')
        cfg['generation_config']=policy.model.generation_config.to_dict();write_json(out/'config.json',cfg)
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                b=bindings[item['question_id']];tool=b['tool'];control=b['control'];seen={}
                for condition in CONDITIONS:
                    h=history(item,tool,condition,control['path'] if control else None)
                    prefix='' if condition=='OLD_T' else FORCED_PREFIX
                    reused=None
                    if condition.endswith('_O') and tool['status']=='unavailable':
                        reused=condition[:-1]+'T';raw=copy.deepcopy(seen[reused])
                    else:raw=policy.generate(h,256,prefix)
                    seen[condition]=raw;pred,error=answer(raw['text'])
                    images=[dict(path=part['image'],sha256=sha256(part['image'])) for turn in h
                            if isinstance(turn['content'],list) for part in turn['content'] if part['type']=='image']
                    record=dict(question_id=item['question_id'],cohort=item['cohort'],condition=condition,history=h,images=images,
                                raw=raw,semantic_answer=pred,reason=error,tool=tool,control=control if condition.endswith('_O') else None,
                                reuse_of=reused,question_version=item['question_version'],evidence_verified=False)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=cfg['expected_records']))
                    print(count,item['cohort'],condition,flush=True)
        write_json(out/'status.json',dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl'),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc),partial_preserved=True));raise
    return str(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--output');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.action=='run' and not args.output:parser.error('--output required')
    print(json.dumps(prepare() if args.action=='prepare' else run(args.output,args.smoke),ensure_ascii=False))

if __name__=='__main__':main()
