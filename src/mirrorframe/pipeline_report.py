"""Strict completed-run report for single-V3 RL/SFT controls.

Called by pipeline_v1 report --output FULL_RUN. Inputs immutable raw and accepted
labels; outputs main tables, paired bootstrap, cost/index and read-only HTML.
Missing cells or identity mismatches fail closed, never synthesize predictions.
"""
import html
import json
import os
from pathlib import Path
from collections import Counter
from urllib.parse import quote
from .io import read_jsonl,write_json,sha256
from .pipeline_resources import ART,PARENT,read_protocol,Replay
from .pipeline_v1 import FORCED_PREFIX,MODES
from .visual_agent_report import metrics,reparse,audit_run,copy_preserved,strict
from .visual_sft_eval import checkpoint_identity
from .paired_report import transitions
from .overlay_report import pair_transition
from .visual_agent_dialogue import first_turn,tool_history


def completed(path):
    path=Path(path);s=json.loads((path/'status.json').read_text())
    if s['status']!='complete' or s['raw_sha256']!=sha256(path/'raw.jsonl'):raise ValueError('incomplete or modified raw')
    cfg=json.loads((path/'config.json').read_text());rows=read_jsonl(path/'raw.jsonl')
    if len(rows)!=s['completed'] or len(rows)!=cfg['expected_records']:raise ValueError('denominator mismatch')
    if len(cfg['modes'])!=len(set(cfg['modes'])) or not set(cfg['modes']).issubset(MODES):raise ValueError('duplicate/unknown modes')
    p=read_protocol();items=read_jsonl(ART/'inputs.jsonl')
    byid={r['question_id']:r for r in items}
    if cfg['action']=='live':ids=p['live_ids']
    elif cfg['action']=='evaluate':ids=[r['question_id'] for r in items if r['split'] in ('calibration','old_dev','new_eval')]
    elif cfg['action']=='smoke':ids=p['smoke_ids']
    else:raise ValueError('completed batch expected')
    expected=[(qid,mode) for i,qid in enumerate(ids) for mode in
        (list(reversed(cfg['modes'])) if cfg['action']=='live' and i%2 else cfg['modes'])]
    if [(r['question_id'],r['mode']) for r in rows]!=expected:raise ValueError('batch identity/order/denominator mismatch')
    if cfg['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('protocol changed')
    frozen=json.loads((ART/'formal_freeze.json').read_text())
    for source,digest in cfg['provenance']['source_sha256'].items():
        if sha256(path/'source_snapshot'/source)!=digest:raise ValueError('source snapshot changed')
    for source,digest in frozen['core_sources'].items():
        if source.startswith('src/') and cfg['provenance']['source_sha256'][Path(source).name]!=digest:
            raise ValueError('runtime differs from frozen core: '+source)
    replay=Replay(p) if cfg['tool_mode']=='cache_replay' else None
    for r in rows:
        item=byid[r['question_id']]
        if r['question_version']!=item['question_version'] or r['image_sha256']!=item['image_sha256']:
            raise ValueError('question/image identity mismatch')
        if r['control']!=('autonomous' if r['mode']=='DYNAMIC' else 'external_forced'):
            raise ValueError('external and autonomous controls confused')
        reparse(r)
        if r['mode']!='FIXED' and r['turns'][0]['history']!=[first_turn(item['image'],item['question'],direct=r['mode']=='C0_FORCED_ANSWER')]:
            raise ValueError('original image/question prompt mismatch')
        for turn in r['turns']:
            raw=turn['raw']
            if len(raw['input_ids'])!=raw['input_tokens'] or len(raw['completion_ids'])!=raw['generated_tokens']:
                raise ValueError('token accounting mismatch')
        if r['mode']=='C0_FORCED_ANSWER':
            raw=r['turns'][0]['raw']
            if raw['forced_prefix']!=FORCED_PREFIX or raw['text']!=FORCED_PREFIX+raw['generated_text']:
                raise ValueError('forced answer modified after generation')
        elif any(t['raw']['forced_prefix'] for t in r['turns']):raise ValueError('unexpected externally forced prefix')
        if r['tool'] and r['turns'][-1]['history']!=tool_history(item['image'],item['question'],r['tool']):
            raise ValueError('actual observation absent or altered in answer context')
        if replay and r['tool']:
            actual=r['tool'];registered=replay(item['image'],item['question'])
            for key in ('status','view_path','view_sha256','failure_kind','execution_mode','execution_key',
                        'execution_sha256','exact_key','historical_executed_question','cache_hits',
                        'current_backend_calls','historical_backend_calls','historical_backend_seconds'):
                if actual.get(key)!=registered.get(key):raise ValueError('replay identity mismatch: '+key)
        if cfg['tool_mode']=='actual_on_demand' and r['tool']:
            t=r['tool'];real=json.loads(Path(t['actual_record']).read_text())
            if (sha256(t['actual_record'])!=t['actual_sha256'] or t['cache_hits'] or
                t['execution_mode']!='actual_on_demand' or real['image_sha256']!=r['image_sha256'] or
                real['question']!=item['question'] or t['current_backend_calls']!=real['tool']['tool_calls']):
                raise ValueError('actual tool identity mismatch')
            status='ok' if real['tool']['status']=='ok' and not real['view']['fallback'] else 'unavailable'
            expected=dict(status=status,view_path=real['view'].get('image') if status=='ok' else None,
                view_sha256=real['view'].get('image_sha256') if status=='ok' else None,
                failure_kind=real['view'].get('failure_kind') or real['tool'].get('failure_kind'),
                current_backend_seconds=real['tool']['elapsed_seconds'],render_seconds=real['view'].get('render_seconds',0.))
            if any(t[k]!=v for k,v in expected.items()):raise ValueError('actual return differs from raw backend/render result')
            if t['status']=='ok' and sha256(t['view_path'])!=t['view_sha256']:raise ValueError('V3 image changed')
    return cfg,rows


def report(run):
    p=read_protocol();run=Path(run).resolve()
    state=json.loads((run/'status.json').read_text())
    if state['status']!='compute_complete_acceptance_pending':raise ValueError('compute dependencies incomplete')
    items=[r for r in read_jsonl(ART/'inputs.jsonl') if r['split'] in ('calibration','old_dev','new_eval')]
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    gold=[]
    for item in items:
        label=labels[item['question_id']]
        if not label['accepted'] or label['question_version']!=item['question_version']:raise ValueError('label identity mismatch')
        gold.append(dict(item,semantic_answer=label['semantic_answer'],sample_id=item['question_id']))
    paths=dict(Agent=run/'forced_Agent',V640=run/'forced_V640',RL=run/'evaluation_RL',SFT=run/'evaluation_SFT')
    cells={};configs={};source_manifest={}
    for name,path in paths.items():
        cfg,rows=completed(path);configs[name]=cfg
        if cfg['modes']!=(['C0_FORCED_ANSWER'] if name in ('Agent','V640') else list(MODES)):
            raise ValueError('checkpoint control cells differ from registered comparison')
        if cfg['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('protocol mismatch')
        expected=p['initial_adapter'] if name=='Agent' else p['v640'] if name=='V640' else checkpoint_identity(run/('rl' if name=='RL' else 'sft')/'adapter')
        if cfg['adapter']!=expected:raise ValueError('wrong checkpoint')
        for mode in cfg['modes']:cells[name+'/'+mode]={r['question_id']:r for r in rows if r['mode']==mode}
        source_manifest[name]=dict(path=str(path),raw_sha256=sha256(path/'raw.jsonl'))
    for name,cfg in configs.items():
        for key in ('python','packages','model_metadata_sha256','weight_files'):
            if cfg['provenance'][key]!=configs['Agent']['provenance'][key]:raise ValueError('evaluation environment differs: '+name+'/'+key)
        if cfg['generation_config']!=configs['Agent']['generation_config']:raise ValueError('evaluation decoding configuration differs')
    delivery=json.loads((PARENT/'artifacts/visual_agent_sft_v1/delivery.json').read_text())
    old_path=Path(delivery['run'])/'evaluation_Agent'
    old=json.loads(Path(p['parent_protocol']).read_text())
    cfg,old_rows=audit_run(old_path,old,items)
    if cfg['adapter']!=p['initial_adapter']:raise ValueError('historical Agent mismatch')
    for key in ('python','packages','model_metadata_sha256','weight_files'):
        if cfg['provenance'][key]!=configs['Agent']['provenance'][key]:raise ValueError('historical environment changed: '+key)
    # Same frozen dialogue, PIL materialization, HFPolicy loader, greedy budget.
    for source in ('visual_agent_dialogue.py','trajectory_dialogue.py','model.py'):
        if cfg['provenance']['source_sha256'][source]!=configs['Agent']['provenance']['source_sha256'][source]:
            raise ValueError('historical input/model implementation changed')
    for mode in ('FIXED','DYNAMIC'):cells['Agent/'+mode]={r['question_id']:r for r in old_rows if r['mode']==mode}
    source_manifest['Agent_historical_fixed_dynamic']=dict(path=str(old_path),raw_sha256=sha256(old_path/'raw.jsonl'),reused_modes=['FIXED','DYNAMIC'])
    expected_ids={r['question_id'] for r in items}
    if len(cells)!=10 or any(set(c)!=expected_ids for c in cells.values()):raise ValueError('main table must contain4410 +490 anchor units')
    partitions={s:[r for r in gold if r['split']==s] for s in ('calibration','old_dev','new_eval')}
    for name,reserve in [('old_dev_original80',False),('old_dev_added20',True)]:
        partitions[name]=[r for r in gold if r['split']=='old_dev' and ('reserve_pairs.jsonl' in labels[r['question_id']]['label_origin'])==reserve]
    results={};comparisons={}
    compare=[('SFT/DYNAMIC','RL/DYNAMIC'),('Agent/DYNAMIC','RL/DYNAMIC')]
    compare += [(name+'/'+mode,name+'/DYNAMIC') for name in ('Agent','RL','SFT') for mode in ('C0_FORCED_ANSWER','FIXED')]
    for split,subset in partitions.items():
        results[split]={};details={};comparisons[split]={}
        for key,index in cells.items():results[split][key],details[key]=metrics(subset,[index[r['question_id']] for r in subset])
        for key,index in cells.items():
            selected=[index[r['question_id']] for r in subset]
            results[split][key]['path_violations']=dict(
                repeated_locate=sum(bool(r['tool']) and strict(r['turns'][-1]['raw']['text'])==dict(action='locate') for r in selected),
                invalid_decision=sum(r['mode']=='DYNAMIC' and r['action'] is None for r in selected))
        for a,b in compare:comparisons[split][a+'__'+b]=dict(**transitions(subset,details[a],details[b]),pairs=pair_transition(subset,details[a],details[b]))
    training={name:json.loads((run/name/'training.json').read_text()) for name in ('rl','sft')}
    for name,t in training.items():
        if t['status']!='training_complete' or not t['effective_update'] or t['initial_trainable_sha256']!=p['initial_trainable_sha256']:
            raise ValueError('training failed or wrong start: '+name)
    live={}
    for name in ('Agent','RL','SFT'):
        cfg,rows=completed(run/('live_'+name));live[name]={}
        expected=p['initial_adapter'] if name=='Agent' else checkpoint_identity(run/('rl' if name=='RL' else 'sft')/'adapter')
        tensor_hash=p['initial_trainable_sha256'] if name=='Agent' else training['rl' if name=='RL' else 'sft']['final_trainable_sha256']
        if cfg['adapter']!=expected or cfg['loaded_lora_sha256']!=tensor_hash or cfg['modes']!=['FIXED','DYNAMIC']:
            raise ValueError('live checkpoint/modes differ from frozen experiment')
        for key in ('python','packages','model_metadata_sha256','weight_files'):
            if cfg['provenance'][key]!=configs['Agent']['provenance'][key]:raise ValueError('live environment differs')
        if cfg['generation_config']!=configs['Agent']['generation_config']:raise ValueError('live decoding differs')
        if len(rows)!=64 or {r['question_id'] for r in rows}!=set(p['live_ids']):raise ValueError('live denominator changed')
        source_manifest['live_'+name]=dict(path=str(run/('live_'+name)),raw_sha256=sha256(run/('live_'+name)/'raw.jsonl'))
        live[name]['model_load_seconds']=cfg['model_load_seconds']
        for mode in ('FIXED','DYNAMIC'):
            rr=[r for r in rows if r['mode']==mode];tt=[r['tool'] for r in rr if r['tool']]
            import numpy as np
            latencies=[r['cost']['end_to_end_seconds'] for r in rr]
            live[name][mode]=dict(latency_p50=float(np.percentile(latencies,50)),latency_p95=float(np.percentile(latencies,95)),
                warm_end_to_end_seconds=sum(r['cost']['end_to_end_seconds'] for r in rr if not (r['tool'] and r['tool']['cold_start'])),
                cold_end_to_end_seconds=sum(r['cost']['end_to_end_seconds'] for r in rr if r['tool'] and r['tool']['cold_start']),n=len(rr),requests=len(tt),actual_backend_calls=sum(t['current_backend_calls'] for t in tt),
                success=sum(t['status']=='ok' for t in tt),failures=dict(Counter(t['failure_kind'] for t in tt if t['status']!='ok')),
                cold_requests=sum(t['cold_start'] for t in tt),warm_requests=sum(not t['cold_start'] for t in tt),
                components={k:sum(r['cost'][k] for r in rr) for k in ('end_to_end_seconds','decision_seconds','generation_seconds','generated_tokens','visual_tokens','image_encodings')},
                tool_components={k:sum(t[k] for t in tt) for k in ('backend_load_seconds','current_backend_seconds','render_seconds','dispatch_seconds')})
    out=ART/'results';out.mkdir(parents=True,exist_ok=False)
    write_json(out/'metrics.json',dict(cells=results,comparisons=comparisons,bootstrap=dict(unit='source_group',repetitions=2000,seed=20260920),evidence_verified=False))
    write_json(out/'costs.json',dict(training=training,live=live,sft_budget=json.loads((run/'sft_budget.json').read_text())))
    write_json(out/'source_manifest.json',source_manifest)
    write_json(ART/'model_index.json',dict(base=p['model'],base_revision=p['model_revision'],Agent=p['initial_adapter'],
        RL=checkpoint_identity(run/'rl/adapter'),SFT=checkpoint_identity(run/'sft/adapter'),storage='adapters/full runs/images/environment remain NAS/local; compact outputs Git'))
    copied={}
    for name in ('rl','sft', 'forced_Agent','forced_V640','evaluation_RL','evaluation_SFT','live_Agent','live_RL','live_SFT'):
        for source in (run/name).glob('*.json*'):
            if source.name=='sampled.jsonl':continue
            dest=ART/'completed'/name/source.name
            copied[str(dest.relative_to(ART))]=copy_preserved(source,dest)
        for source in (run/name).glob('actual_tool_*/raw.json'):
            dest=ART/'completed'/name/source.relative_to(run/name)
            copied[str(dest.relative_to(ART))]=copy_preserved(source,dest)
    write_json(ART/'compact_manifest.json',dict(files=copied,full_run=str(run)))
    page(out,gold,cells)
    lines=['# 单次V3 Agent：一轮GRPO与追加SFT开发实验','',
        '用途：报告冻结三模式对照、训练及在线成本。使用：结合metrics.json、costs.json、raw及逐题页复算；全部evidence_verified=false。','',
        '|划分|checkpoint/模式|正确/题数|两题均正确/源图|请求|格式失败|','|---|---|---|---|---|---|']
    for split,values in results.items():
        for key,m in values.items():lines.append(f"|{split}|{key}|{m['correct']}/{m['n']}|{m['pair_correct']}/{m['pair_n']}|{m['tools']['requests']}|{m['status_counts'].get('format_failure',0)}|")
    lines+=['','|划分|比较|纠错/致错|单题差及95%区间|配对差及95%区间|','|---|---|---|---|---|']
    for split in ('old_dev','new_eval'):
        for key,c in comparisons[split].items():lines.append(f"|{split}|{key}|{c['wrong_to_right']}/{c['right_to_wrong']}|{c['net_accuracy_change']:.4f} {c['net_change_ci95']}|{c['pairs']['net_accuracy_change']:.4f} {c['pairs']['net_change_ci95']}|")
    lines+=['','|训练|optimizer步|非零LR步|工作流秒|样本/轨迹暴露|目标token|全部模型输入token|全部视觉token|','|---|---|---|---|---|---|---|---|']
    for name,t in training.items():
        passes=t.get('pass_costs')
        all_input=sum(c['input_tokens'] for c in passes.values()) if passes else t['input_tokens']+t['supervised_tokens']
        all_visual=sum(c['visual_tokens'] for c in passes.values()) if passes else t['visual_tokens']
        exposure=t.get('rollouts',t.get('micro_steps'))
        lines.append(f"|{name}|{t['optimizer_steps']}|{t['nonzero_lr_updates']}|{t['workflow_seconds']:.3f}|{exposure}|{t['supervised_tokens']}|{all_input}|{all_visual}|")
    lines+=['','|在线checkpoint/模式|题数|实际请求|成功|cold请求|端到端总秒|p50秒|p95秒|','|---|---|---|---|---|---|---|---|']
    for name,values in live.items():
        for mode in ('FIXED','DYNAMIC'):
            v=values[mode]
            lines.append(f"|{name}/{mode}|{v['n']}|{v['requests']}|{v['success']}|{v['cold_requests']}|{v['components']['end_to_end_seconds']:.3f}|{v['latency_p50']:.3f}|{v['latency_p95']:.3f}|")
    lines+=['','实际训练/在线组件成本与冷启动在costs.json；完整body/screen、身体左右召回、失败、请求、历史缓存去重在metrics.json。',
        '强制answer与旧C0指令遵循协议不同。所有失败计入主分母；区间跨零不等于等效；减少请求不等于整体提速。',
        '本轮一次配置、单种子及历史开发数据，不作独立泛化主张。不自动追加实验；第二阶段身份机制未执行。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'verification.json',dict(status='passed',main_units=4410,v640_anchor=490,raw_reparsed=True,baseline_identity_reused=True))
    return dict(output=str(out),main_units=4410,v640_anchor=490,independent_acceptance_pending=True)


def page(out,gold,cells):
    cards=[]
    for r in gold:
        qid=r['question_id'];truth=r['semantic_answer'];base=cells['SFT/DYNAMIC'][qid];target=cells['RL/DYNAMIC'][qid]
        change='improve' if target['semantic_answer']==truth and base['semantic_answer']!=truth else 'harm' if base['semantic_answer']==truth and target['semantic_answer']!=truth else 'same'
        tool=cells['RL/FIXED'][qid]['tool'];images=[('原图',r['image'])]
        if tool['status']=='ok':images.append(('实际V3，仅请求后可见',tool['view_path']))
        pictures=''.join('<figure><figcaption>'+title+'</figcaption><img loading="lazy" src="'+quote(os.path.relpath(path,out))+'"></figure>' for title,path in images)
        raw={key:dict(action=value[qid]['action'],answer=value[qid]['semantic_answer'],correct=value[qid]['semantic_answer']==truth,
            tool_status=value[qid]['tool']['status'] if value[qid]['tool'] else 'not_called',raw=[t['raw']['text'] for t in value[qid]['turns']]) for key,value in cells.items()}
        cards.append('<article data-change="'+change+'" data-split="'+r['split']+'"><h3>'+html.escape(qid)+'</h3><p>'+html.escape(r['question'])+' 标签 '+truth+'</p><div class="images">'+pictures+'</div><details><summary>全部checkpoint动作、答案与原文</summary><pre>'+html.escape(json.dumps(raw,ensure_ascii=False,indent=2))+'</pre></details></article>')
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>单次V3 Pipeline逐题核验</title><style>body{font:16px sans-serif;margin:24px}article{border-top:1px solid #aaa;padding:12px}.images{display:flex}figure{width:45%}img{max-width:100%;max-height:350px}pre{white-space:pre-wrap}</style><h1>单次V3 Pipeline逐题核验</h1><p>RL动态相对SFT-Control动态的改善/退化；开发实验，evidence_verified=false。</p><a href="metrics.json">完整指标</a> <a href="costs.json">成本</a><select id="change"><option value="all">全部变化</option><option value="improve">改善</option><option value="harm">退化</option><option value="same">不变</option></select><select id="split"><option value="all">全部划分</option><option>calibration</option><option>old_dev</option><option>new_eval</option></select>'''+''.join(cards)+'''<script>function filter(){document.querySelectorAll('article').forEach(x=>x.hidden=(change.value!=='all'&&x.dataset.change!==change.value)||(split.value!=='all'&&x.dataset.split!==split.value))}document.querySelectorAll('select').forEach(x=>x.onchange=filter)</script></html>'''
    (out/'review.html').write_text(text)
