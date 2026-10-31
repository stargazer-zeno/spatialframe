"""Audit and report frozen fair-teacher and matched-model experiments.

Usage: agent_teacher_v2 report --teacher COMPLETE_TEACHER [--output MATCHED_RUN].
Reads exact raw, accepted gold and saved identities; outputs integer/cluster
statistics, compact evidence, model index, Chinese report and review page.
"""
from collections import Counter, defaultdict
import html
import json
import os
from pathlib import Path
from urllib.parse import quote
from .agent_teacher_v2 import ART, read_protocol, isolation
from .pipeline_resources import ROOT, ART as PARENT_ART, Replay
from .pipeline_v1 import MODES, FORCED_PREFIX
from .io import read_jsonl, write_json, sha256
from .visual_agent_report import metrics, reparse, strict, copy_preserved
from .visual_agent_dialogue import first_turn, tool_history
from .visual_sft_eval import checkpoint_identity
from .paired_report import transitions
from .overlay_report import pair_transition


def completed(path,items,modes,adapter):
    path=Path(path);s=json.loads((path/'status.json').read_text())
    if s['status']!='complete' or s['raw_sha256']!=sha256(path/'raw.jsonl'):raise ValueError('incomplete or modified raw')
    cfg=json.loads((path/'config.json').read_text());rows=read_jsonl(path/'raw.jsonl')
    if len(rows)!=s['completed'] or len(rows)!=cfg['expected_records']:raise ValueError('denominator mismatch')
    if len(cfg['modes'])!=len(set(cfg['modes'])) or not set(cfg['modes']).issubset(MODES):raise ValueError('duplicate/unknown modes')
    p=read_protocol()
    byid={r['question_id']:r for r in items}
    ids=[r['question_id'] for r in items]
    if cfg['modes']!=modes or cfg['adapter']!=adapter:raise ValueError('wrong model/modes')
    expected=[(qid,mode) for i,qid in enumerate(ids) for mode in
        (list(reversed(cfg['modes'])) if cfg['action']=='live' and i%2 else cfg['modes'])]
    if [(r['question_id'],r['mode']) for r in rows]!=expected:raise ValueError('batch identity/order/denominator mismatch')
    if cfg['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('protocol changed')
    for source,digest in cfg['provenance']['source_sha256'].items():
        if sha256(path/'source_snapshot'/source)!=digest:raise ValueError('source snapshot changed')
    for source,digest in p['v2_core_sources'].items():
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


def teacher_report(teacher):
    """Independently reparse raw; do not use builder's cached opportunity flags."""
    p=read_protocol();items=read_jsonl(PARENT_ART/'inputs.jsonl');isolation(items)
    byid={r['question_id']:r for r in items};items=[byid[k] for k in p['train_order']]
    cfg,raw=completed(teacher,items,p['teacher_modes'],p['initial_adapter'])
    if cfg['loaded_lora_sha256']!=p['initial_trainable_sha256']:raise ValueError('teacher wrong V640 tensors')
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    for r in items:
        label=labels[r['question_id']]
        if not label['accepted'] or label['question_version']!=r['question_version']:raise ValueError('gold version/acceptance mismatch')
    gold=[dict(r,semantic_answer=labels[r['question_id']]['semantic_answer'],sample_id=r['question_id']) for r in items]
    cells={mode:{r['question_id']:r for r in raw if r['mode']==mode} for mode in p['teacher_modes']}
    stats={};details={}
    for mode in p['teacher_modes']:stats[mode],details[mode]=metrics(gold,list(cells[mode].values()))
    opportunities=[];counts=Counter();cross=Counter();formats=Counter();pairs=defaultdict(list);strata={}
    old=read_jsonl(ROOT/'artifacts/reward_pilot_v1/diagnosis/teacher_classification.jsonl')
    # Old classification is read for provenance comparison, not teacher targets.
    old_byid={r['question_id']:r for r in old}
    for item in gold:
        q=item['question_id'];d=cells['C0_FORCED_ANSWER'][q];t=cells['FIXED'][q]
        a=strict(d['turns'][-1]['raw']['text']);b=strict(t['turns'][-1]['raw']['text'])
        da=a.get('semantic_answer') if a and a['action']=='answer' else None
        ta=b.get('semantic_answer') if b and b['action']=='answer' else None
        dc=da==item['semantic_answer'];tc=ta==item['semantic_answer'];ok=t['tool']['status']=='ok'
        call=da in ('left','right') and not dc and tc and ok;direct=dc and not tc
        category=('both_correct' if dc and tc else 'direct_wrong_tool_correct' if tc else 'direct_correct_tool_wrong' if dc else 'both_wrong')
        cross[category]+=1;counts[category if ok else 'tool_unavailable']+=1
        stratum='/'.join([item['frame'],item['semantic_answer'],'ok' if ok else 'unavailable'])
        bucket=strata.setdefault(stratum,Counter())
        bucket.update(n=1,d_correct=int(dc),t_correct=int(tc),call_positive=int(call),direct_positive=int(direct))
        bucket[category]+=1
        for name,value in [('d_format_failure',da is None),('t_format_failure',ta is None),('d_unknown',da=='unknown'),('t_unknown',ta=='unknown')]:formats[name]+=int(value)
        pairs[item['pair_id']].append(dc or tc)
        opportunities.append(dict(question_id=q,d_correct=dc,t_correct=tc,call=call,direct=direct,
            active=call or direct,category=category if ok else 'tool_unavailable',old=old_byid[q]))
    computed={r['question_id']:r for r in opportunities}
    stored=read_jsonl(ART/'dataset/opportunities.jsonl')
    if len(stored)!=1280 or {r['question_id'] for r in stored}!=set(computed):raise ValueError('opportunity denominator')
    for r in stored:
        for k in ('d_correct','t_correct','call','direct','active','category'):
            if r[k]!=computed[r['question_id']][k]:raise ValueError('independent opportunity disagreement: '+k)
    for arm in p['arms']:
        data=read_jsonl(ART/'dataset'/arm/'examples.jsonl')
        for i,q in enumerate(p['train_order']):
            item=byid[q];op=computed[q];d,t=data[2*i:2*i+2]
            target=dict(action='answer',semantic_answer=labels[q]['semantic_answer'])
            if d['question_id']!=q or t['question_id']!=q:raise ValueError('frozen training order mismatch')
            expected=dict(action='locate') if arm=='Agent-v2' and op['call'] else target
            if d['target']!=expected or t['target']!=target:raise ValueError('training target mismatch')
            if d['history']!=[first_turn(item['image'],item['question'])] or t['history']!=cells['FIXED'][q]['turns'][0]['history']:
                raise ValueError('training inputs differ from current question/actual observation')
            if d['active']!=op['active'] or d['weight']!=int(op['active']) or not t['active'] or t['weight']!=1:
                raise ValueError('training effective mask mismatch')
    from .agent_teacher_v2_controller import matched_data
    matching=matched_data()
    result=dict(status='passed',teacher=str(teacher),raw_sha256=sha256(Path(teacher)/'raw.jsonl'),
        cells=stats,categories=dict(counts),correctness_cross=dict(cross),formats=dict(formats),
        strata={k:dict(v) for k,v in strata.items()},
        call_positives=sum(r['call'] for r in opportunities),direct_positives=sum(r['direct'] for r in opportunities),
        oracle=dict(question_correct=sum(r['d_correct'] or r['t_correct'] for r in opportunities),question_n=1280,
            pair_correct=sum(all(v) for v in pairs.values()),pair_n=640,deployable=False),
        transitions=dict(**transitions(gold,details['C0_FORCED_ANSWER'],details['FIXED']),
            pairs=pair_transition(gold,details['C0_FORCED_ANSWER'],details['FIXED'])),
        matched=matching,evidence_verified=False)
    result['old_positive_cross']=dict(Counter((str(r['old']['old_call_target'])+' -> '+str(r['call'])) for r in opportunities))
    result['side_distribution']=dict(
        call_positive_by_gold={side:sum(v['call_positive'] for k,v in strata.items() if k.split('/')[1]==side) for side in ('left','right')},
        available_harm_by_gold={side:sum(v['direct_positive'] for k,v in strata.items() if k.split('/')[1]==side and k.endswith('/ok')) for side in ('left','right')},
        predicted={mode:dict(Counter(strict(r['turns'][-1]['raw']['text'])['semantic_answer'] for r in cells[mode].values() if strict(r['turns'][-1]['raw']['text']) and strict(r['turns'][-1]['raw']['text'])['action']=='answer')) for mode in p['teacher_modes']})
    result['old_162']=dict(total=sum(r['old']['old_call_target'] for r in opportunities),
        format_failure=sum(r['old']['old_call_target'] and r['old']['category']=='direct_format_failure_fixed_correct' for r in opportunities),
        retained=sum(r['old']['old_call_target'] and r['call'] for r in opportunities),
        removed=sum(r['old']['old_call_target'] and not r['call'] for r in opportunities),
        added=sum(not r['old']['old_call_target'] and r['call'] for r in opportunities))
    if result['old_162']['total']!=162 or result['old_162']['format_failure']!=65:raise ValueError('legacy positive provenance mismatch')
    out=ART/'teacher_audit';out.mkdir(exist_ok=True)
    write_json(out/'independent.json',result)
    write_json(out/'old_new_cross.json',opportunities)
    lines=['# 公平接口工具机会审计','',
        '用途：从完整1280题D/T原始输出独立复算；工具ok不代表定位正确，evidence_verified=false。','',
        '|路径|正确/1280|两题均正确/640|body|screen|身体左召回|身体右召回|',
        '|---|---|---|---|---|---|---|']
    for name,m in stats.items():
        lines.append(f"|{name}|{m['correct']}|{m['pair_correct']}|{m['frames']['body']}|{m['frames']['screen']}|{m['body_recall']['left']}|{m['body_recall']['right']}|")
    lines += ['','|题型/标签/工具状态|题数|D正确|T正确|严格调用正例|D对T错|',
        '|---|---|---|---|---|---|']
    for key,m in sorted(strata.items()):
        lines.append(f"|{key}|{m['n']}|{m['d_correct']}|{m['t_correct']}|{m['call_positive']}|{m['direct_positive']}|")
    lines += ['',f"严格纠错调用正例：{result['call_positives']}；直接回答正例：{result['direct_positives']}。",
        f"互斥五类：{result['categories']}；完整正确性交叉：{result['correctness_cross']}。",
        f"格式/unknown：{result['formats']}。",
        f"左右分布：{result['side_distribution']}。工具后消息、回答接口与实际观察的作用尚未分离，左右偏移不能直接归因于几何定位质量；unavailable分层保留在上表。",
        f"旧162正例变化：{result['old_162']}。旧格式失败65条是缺乏合法内容错误证据的调用监督，不表示这些题都没有工具收益。",
        f"事后gold路径oracle上界：{result['oracle']}，不是可部署Agent成绩。",
        '所有题都进入分母；无正例则停止训练，否则按冻结两组方案继续，不设额外收益门槛。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    teacher_page(out,gold,cells)
    return result


def report(args):
    p=read_protocol();teacher=Path(args.teacher).resolve();audit=teacher_report(teacher)
    if not args.output:
        if audit['call_positives']!=0:raise ValueError('positive signal requires matched experiment before final report')
        (ROOT/'docs/agent_teacher_v2_report.md').write_text((ART/'teacher_audit/report.md').read_text()+
            '\n真实调用正例为0，现有教师无法提供本轮所需的正调用信号；按协议不执行后续训练、评价或在线检查。不进入RL。下一项建议：先改善实际工具观察的纠错能力。\n')
        return audit
    run=Path(args.output).resolve();state=json.loads((run/'controller.json').read_text())
    if state['status']!='compute_complete_audit_pending':raise ValueError('matched compute incomplete')
    items=read_jsonl(PARENT_ART/'inputs.jsonl');labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    for r in items:
        label=labels[r['question_id']]
        if not label['accepted'] or label['question_version']!=r['question_version']:raise ValueError('gold version/acceptance mismatch')
    gold=[dict(r,semantic_answer=labels[r['question_id']]['semantic_answer'],sample_id=r['question_id']) for r in items if r['split'] in p['evaluation']['split_order']]
    training={arm:json.loads((run/('train_'+arm)/'training.json').read_text()) for arm in p['arms']}
    from .agent_teacher_v2_training import verify
    for arm,t in training.items():
        verify(run/('train_'+arm))
        if t['micro_steps']!=2560 or t['optimizer_steps']!=320 or t['initial_trainable_sha256']!=p['initial_trainable_sha256'] or not t['effective_updates']:
            raise ValueError('formal training identity/updates')
    checkpoints={'V640':p['initial_adapter'],**{arm:checkpoint_identity(run/('train_'+arm)/'adapter') for arm in p['arms']}}
    cells={name+'/'+mode:{} for name in checkpoints for mode in MODES};sources={};configs=[]
    for split in p['evaluation']['split_order']:
        subset=[r for r in gold if r['split']==split]
        for name,adapter in checkpoints.items():
            path=run/('eval_'+split+'_'+name);cfg,rows=completed(path,subset,list(MODES),adapter);configs.append(cfg)
            expected=p['initial_trainable_sha256'] if name=='V640' else training[name]['final_trainable_sha256']
            if cfg['loaded_lora_sha256']!=expected:raise ValueError('wrong loaded final adapter')
            for row in rows:cells[name+'/'+row['mode']][row['question_id']]=row
            sources[path.name]=dict(path=str(path),raw_sha256=sha256(path/'raw.jsonl'))
    for cfg in configs[1:]:
        if cfg['generation_config']!=configs[0]['generation_config']:raise ValueError('decoding mismatch')
        for k in ('python','packages','model_metadata_sha256','weight_files'):
            if cfg['provenance'][k]!=configs[0]['provenance'][k]:raise ValueError('environment mismatch')
    partitions={split:[r for r in gold if r['split']==split] for split in p['evaluation']['split_order']}
    for name,reserve in [('old_dev_original80',False),('old_dev_added20',True)]:
        partitions[name]=[r for r in gold if r['split']=='old_dev' and ('reserve_pairs.jsonl' in labels[r['question_id']]['label_origin'])==reserve]
    if [len(partitions[k]) for k in ('old_dev_original80','old_dev_added20')]!=[160,40]:raise ValueError('old dev partition identity')
    historical=ROOT/'artifacts/visual_agent_sft_v1/completed/evaluation_Agent'
    historical_cfg=json.loads((historical/'config.json').read_text())
    historical_state=json.loads((historical/'status.json').read_text())
    if historical_state['status']!='complete' or sha256(historical/'raw.jsonl')!=historical_state['raw_sha256']:
        raise ValueError('historical Agent reference incomplete/changed')
    historical_rows=read_jsonl(historical/'raw.jsonl')
    historical_dynamic=[r for r in historical_rows if r['mode']=='DYNAMIC']
    if len(historical_dynamic)!=490 or {r['question_id'] for r in historical_dynamic}!={r['question_id'] for r in gold}:
        raise ValueError('historical reference denominator')
    legacy_index=json.loads((ROOT/'artifacts/visual_agent_sft_v1/model_index.json').read_text())
    if historical_cfg['adapter']!=legacy_index['Agent']:raise ValueError('historical checkpoint identity')
    cells['Old-Agent-reference/DYNAMIC']={r['question_id']:r for r in historical_dynamic}
    sources['historical_Agent_reference']=dict(path=str(historical),raw_sha256=sha256(historical/'raw.jsonl'),matched_control=False)
    compare=[('A-Control/DYNAMIC' ,'Agent-v2/DYNAMIC'),('Agent-v2/C0_FORCED_ANSWER','Agent-v2/DYNAMIC'),('Agent-v2/FIXED','Agent-v2/DYNAMIC'),('V640/C0_FORCED_ANSWER','A-Control/C0_FORCED_ANSWER')]
    compare += [('Old-Agent-reference/DYNAMIC','Agent-v2/DYNAMIC')]
    compare += [(name+'/C0_FORCED_ANSWER',name+'/FIXED') for name in checkpoints]
    results={};comparisons={}
    for split,subset in partitions.items():
        results[split]={};details={};comparisons[split]={}
        for key,index in cells.items():results[split][key],details[key]=metrics(subset,[index[r['question_id']] for r in subset])
        for a,b in compare:
            comparisons[split][a+'__'+b]=dict(**transitions(subset,details[a],details[b]),pairs=pair_transition(subset,details[a],details[b]))
    byid={r['question_id']:r for r in items};live_items=[byid[q] for q in p['live_ids']]
    cfg,live=completed(run/'online_Agent-v2',live_items,['DYNAMIC'],checkpoints['Agent-v2'])
    if cfg['loaded_lora_sha256']!=training['Agent-v2']['final_trainable_sha256']:raise ValueError('online adapter mismatch')
    tools=[r['tool'] for r in live if r['tool']]
    online=dict(n=len(live),requests=len(tools),actual_backend_calls=sum(t['current_backend_calls'] for t in tools),
        success=sum(t['status']=='ok' for t in tools),unavailable=sum(t['status']!='ok' for t in tools),
        cache_hits=sum(t['cache_hits'] for t in tools),components={k:sum(r['cost'][k] for r in live) for k in
        ('end_to_end_seconds','decision_seconds','generation_seconds','generated_tokens','visual_tokens','image_encodings')},
        tool_components={k:sum(t[k] for t in tools) for k in ('backend_load_seconds','current_backend_seconds','render_seconds','dispatch_seconds')},
        note='frozen train subset, process check only; zero requests is not autonomous backend success')
    out=ART/'results';out.mkdir(parents=True,exist_ok=False)
    write_json(out/'metrics.json',dict(cells=results,comparisons=comparisons,bootstrap=dict(unit='source_group',repetitions=2000,seed=20260920),evidence_verified=False))
    training_costs={}
    for arm in p['arms']:
        steps=read_jsonl(run/('train_'+arm)/'steps.jsonl')
        rows=read_jsonl(run/('train_'+arm)/'examples.jsonl')
        training_costs[arm]=dict(active_records=sum(r['active'] for r in rows),
            zero_loss_slots=sum(not r['active'] for r in rows),
            effective_questions=len({r['question_id'] for r in rows if r['active']}),
            effective_decision_questions=sum(r['active'] and r['task']=='decision' for r in rows),
            supervised_tokens=sum(r['supervised_tokens'] for r in steps),
            prepared_prefix_tokens=sum(r['prefix_tokens'] for r in steps),
            model_input_tokens=sum(r['model_input_tokens'] for r in steps),
            prepared_visual_tokens=sum(r['prepared_visual_tokens'] for r in steps),
            model_visual_tokens=sum(r['visual_tokens'] for r in steps),
            nonzero_gradient_updates=sum(r['optimizer_updated'] and r['gradient_norm']>0 for r in steps),
            nonzero_lr_updates=sum(r['optimizer_updated'] and r['learning_rate']>0 for r in steps),
            effective_updates=sum(r['optimizer_updated'] and r['gradient_norm']>0 and r['learning_rate']>0 for r in steps),
            GPU_training_wall_seconds=training[arm]['training_seconds'],peak_gpu_bytes=training[arm]['peak_gpu_bytes'])
    write_json(out/'costs.json',dict(training=training,training_accounting=training_costs,online=online,
        note='GPU training time is measured single-GPU training-loop wall time, including preprocessing/logging; not isolated CUDA kernel time. Prepared token counts include zero-loss slots; model input/visual counts exclude those skipped forwards.'))
    write_json(out/'source_manifest.json',sources)
    write_json(ART/'model_index.json',dict(models=checkpoints,base=p['model'],base_revision=p['model_revision'],storage='weights/full runs NAS; compact raw/reports Git',training_source=json.loads((run/'training_source_freeze.json').read_text())))
    copied={}
    for path in [teacher]+[path for path in run.iterdir() if path.is_dir() and path.name.startswith(('train_','smoke_','eval_','online_'))]:
        for source in path.glob('*.json*'):
            dest=ART/'completed'/path.name/source.name;copied[str(dest.relative_to(ART))]=copy_preserved(source,dest)
        for source in path.glob('actual_tool_*/raw.json'):
            dest=ART/'completed'/path.name/source.relative_to(path);copied[str(dest.relative_to(ART))]=copy_preserved(source,dest)
    write_json(ART/'compact_manifest.json',dict(files=copied,full_run=str(run),teacher=str(teacher)))
    page(out,gold,cells)
    lines=['# 公平工具教师与 Agent-v2 匹配对照','',
        '用途：报告冻结单种子开发实验；结合raw、整数复算和逐题页面阅读。历史开发暴露与evidence_verified=false不变。','',
        f"公平接口下严格工具纠错正例 {audit['call_positives']}/1280；可用性分层 {audit['categories']}。",
        f"格式/unknown：{audit['formats']}。事后gold路径oracle为 {audit['oracle']}，不可部署，不进入模型。",
        f"教师左右分布：{audit['side_distribution']}；成功观察、失败消息与工具后回答接口的贡献未分离，不把左右偏移直接归因于定位器。",
        '旧162调用正例中65由直答格式失败造成，不能作为真实工具内容纠错；逐题变化见teacher_audit/old_new_cross.json。','',
        '|划分|模型/模式|正确/题|两题均正确/对|调用|格式失败|','|---|---|---|---|---|---|']
    for split,values in results.items():
        for key,m in values.items():lines.append(f"|{split}|{key}|{m['correct']}/{m['n']}|{m['pair_correct']}/{m['pair_n']}|{m['tools']['requests']}|{m['status_counts'].get('format_failure',0)}|")
    lines+=['','|划分|比较（后者减前者）|纠错/致错|配对差|配对95%区间|','|---|---|---|---|---|']
    eligible=True
    for split in ('old_dev','new_eval'):
        for key,c in comparisons[split].items():
            lines.append(f"|{split}|{key}|{c['wrong_to_right']}/{c['right_to_wrong']}|{c['pairs']['net_accuracy_change']:.4f}|{c['pairs']['net_change_ci95']}|")
        for a,b in compare[:2]:eligible &= comparisons[split][a+'__'+b]['pairs']['net_accuracy_change']>0
    conclusion=('两个评价划分动态相对匹配控制及自身直答均有改善，可建议下一轮无调用惩罚RL正式对照；区间跨零仍只是候选信号。' if eligible else
        '动态没有在两个评价划分同时超过匹配控制和自身公平直答，不能据旧Agent提升归因于工具选择，本轮不默认进入RL。')
    lines+=['','|训练组|有效记录/保留槽|有效监督题/决策题|目标token|模型输入/视觉token|非零梯度/LR更新|训练墙钟秒|峰值显存字节|',
        '|---|---|---|---|---|---|---|---|']
    for arm,c in training_costs.items():
        lines.append(f"|{arm}|{c['active_records']}/2560|{c['effective_questions']}/{c['effective_decision_questions']}|{c['supervised_tokens']}|{c['model_input_tokens']}/{c['model_visual_tokens']}|{c['nonzero_gradient_updates']}/{c['nonzero_lr_updates']}|{c['GPU_training_wall_seconds']:.3f}|{c['peak_gpu_bytes']}|")
    lines+=['','无loss槽不计有效监督记录，但保留在2560槽和320次名义更新中；训练墙钟包含预处理/日志，不冒称纯GPU kernel时间。',conclusion,'未按结果重训、挑checkpoint或增加种子。两组目标长度与实际成本不同，不声称纯动作token隔离。',
        f'在线冻结32题：{online}。',
        '全部题含unknown/格式失败进入分母；完整body/screen、身体左右召回、工具失败和token成本见metrics.json及costs.json。',
        '报告生成不等于最终验收；独立raw复算、浏览器与最终测试另记。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'docs/agent_teacher_v2_report.md').write_text('\n'.join(lines)+'\n')
    return dict(output=str(out),main_records=4410,online_records=32,independent_acceptance_pending=True)


def page(out,gold,cells):
    """Static original/actual-observation page with selectable comparison filters."""
    cards=[]
    for r in gold:
        q=r['question_id'];truth=r['semantic_answer'];tool=cells['Agent-v2/FIXED'][q]['tool']
        images=[('原图',r['image'])]
        if tool['status']=='ok':images.append(('实际V3观察（仅工具路径使用）',tool['view_path']))
        pics=''.join('<figure><figcaption>'+label+'</figcaption><img loading="lazy" src="'+quote(os.path.relpath(path,out))+'"></figure>' for label,path in images)
        values={key:dict(action=index[q]['action'],control=index[q].get('control','historical_dynamic'),answer=index[q]['semantic_answer'],correct=index[q]['semantic_answer']==truth,
            requested=index[q]['tool_requests'],tool_status=index[q]['tool']['status'] if index[q]['tool'] else 'not_called',
            raw=[t['raw']['text'] for t in index[q]['turns']]) for key,index in cells.items()}
        flags={}
        target=values['Agent-v2/DYNAMIC']['correct']
        for name,key in [('control','A-Control/DYNAMIC'),('direct','Agent-v2/C0_FORCED_ANSWER'),('fixed','Agent-v2/FIXED')]:
            before=values[key]['correct'];flags[name]='improve' if target and not before else 'harm' if before and not target else 'same'
        attrs=' '.join('data-'+key+'="'+value+'"' for key,value in flags.items())
        cards.append('<article '+attrs+' data-split="'+r['split']+'"><h3>'+html.escape(q)+'</h3><p>'+html.escape(r['question'])+' 标签 '+truth+'</p><div class="images">'+pics+'</div><details><summary>各模型动作、答案、原文</summary><pre>'+html.escape(json.dumps(values,ensure_ascii=False,indent=2))+'</pre></details></article>')
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Agent-v2 逐题检查</title><style>body{font:16px sans-serif;margin:24px}article{border-top:1px solid #aaa;padding:12px}.images{display:flex}figure{width:45%}img{max-width:100%;max-height:350px}pre{white-space:pre-wrap}</style><h1>Agent-v2 逐题检查</h1><p>开发实验，evidence_verified=false。工具返回ok不等于定位正确。</p><select id="comparison"><option value="control">动态对匹配控制</option><option value="direct">动态对自身直答</option><option value="fixed">动态对自身固定工具</option></select><select id="change"><option value="all">全部</option><option value="improve">改善</option><option value="harm">退化</option><option value="same">不变</option></select><select id="split"><option value="all">全部划分</option><option>calibration</option><option>old_dev</option><option>new_eval</option></select>'''+''.join(cards)+'''<script>function filter(){const c=document.getElementById('comparison').value;const v=document.getElementById('change').value;const s=document.getElementById('split').value;document.querySelectorAll('article').forEach(x=>x.hidden=(v!=='all'&&x.dataset[c]!==v)||(s!=='all'&&x.dataset.split!==s))}document.querySelectorAll('select').forEach(x=>x.onchange=filter)</script></html>'''
    (out/'review.html').write_text(text)


def teacher_page(out,gold,cells):
    """Show all train examples with actual D/T outputs and availability."""
    cards=[]
    for item in gold:
        q=item['question_id'];truth=item['semantic_answer'];d=cells['C0_FORCED_ANSWER'][q];t=cells['FIXED'][q]
        dc=d['semantic_answer']==truth;tc=t['semantic_answer']==truth
        change='improve' if tc and not dc else 'harm' if dc and not tc else 'same'
        images=[('原图',item['image'])]
        if t['tool']['status']=='ok':images.append(('实际V3观察',t['tool']['view_path']))
        pics=''.join('<figure><figcaption>'+title+'</figcaption><img loading="lazy" src="'+quote(os.path.relpath(path,out))+'"></figure>' for title,path in images)
        raw={k:dict(action=v['action'],control=v['control'],tool_requests=v['tool_requests'],answer=v['semantic_answer'],raw=v['turns'][-1]['raw']['text']) for k,v in [('D',d),('T',t)]}
        cards.append('<article data-change="'+change+'"><h3>'+html.escape(q)+'</h3><p>'+html.escape(item['question'])+' 标签 '+truth+' 工具 '+t['tool']['status']+'</p>'+pics+'<pre>'+html.escape(json.dumps(raw,ensure_ascii=False))+'</pre></article>')
    (out/'review.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>公平教师逐题核验</title><style>img{max-width:420px;max-height:300px}figure{display:inline-block}pre{white-space:pre-wrap}article{border-top:1px solid #aaa}</style><h1>公平教师1280题核验</h1><p>evidence_verified=false；oracle不进入输入。</p><select id="change"><option value="all">全部</option><option value="improve">工具纠错</option><option value="harm">工具致错</option><option value="same">不变</option></select>'+''.join(cards)+'<script>document.getElementById("change").onchange=function(){document.querySelectorAll("article").forEach(x=>x.hidden=this.value!=="all"&&x.dataset.change!==this.value)}</script></html>')
