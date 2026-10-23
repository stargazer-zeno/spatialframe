"""Audit all six Agent cells from raw and build metrics plus a simple review page.

Called by visual_agent_run report with a completed stage directory. Reads raw,
accepted labels and frozen identities; writes compact Git evidence and Chinese
results. No model output, annotation or historical protocol is rewritten.
"""
from collections import Counter,defaultdict
import html
import json
import os
from pathlib import Path
import shutil
from urllib.parse import quote
from .io import sha256,read_jsonl,write_json
from .visual_agent_data import ART,protocol,Cache
from .visual_agent_dialogue import first_turn,tool_history
from .visual_sft_eval import checkpoint_identity
from .evaluate import bootstrap
from .paired_report import transitions
from .overlay_report import pair_transition


def stage_directory(run,name):
    """Resolve complete imported stages through an explicit CIFS-safe path map."""
    run=Path(run);mapping=run/'dependency_paths.json'
    if mapping.exists():
        identity=json.loads((run/'identity.json').read_text())
        if identity['dependency_paths_sha256']!=sha256(mapping):raise ValueError('dependency mapping changed')
        data=json.loads(mapping.read_text())
        allowed={'smoke','teacher','dataset','training_smoke','smoke_reload','training'}
        if data['version']!='completed_stage_path_map_v1' or set(data['directories'])!=allowed:
            raise ValueError('invalid complete-stage mapping')
        if name in allowed:return Path(data['directories'][name]).resolve()
    return run/name


def copy_preserved(source,dest):
    """Copy compact evidence once, or verify an existing byte-identical backup."""
    source,dest=Path(source),Path(dest);digest=sha256(source)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if sha256(dest)!=digest:raise ValueError('refuse to overwrite compact raw: '+str(dest))
    else:shutil.copyfile(source,dest)
    if sha256(dest)!=digest:raise ValueError('copy verification failed')
    return dict(source=str(source),sha256=digest)


def strict(text):
    """Independent object parser, with duplicates/arrays/additional keys rejected."""
    class Pairs(list):pass
    try:
        obj=json.loads(text,object_pairs_hook=Pairs)
        if not isinstance(obj,Pairs) or len(obj)!=len(dict(obj)):return None
        obj=dict(obj)
        if obj=={'action':'locate'}:return obj
        if set(obj)=={'action','semantic_answer'} and obj['action']=='answer' and obj['semantic_answer'] in ('left','right','unknown'):return obj
    except (ValueError,TypeError):pass
    return None


def reparse(r):
    turns=r['turns'];mode=r['mode'];call=mode=='FIXED'
    initial=strict(turns[0]['raw']['text']) if mode!='FIXED' else None
    if mode=='DYNAMIC':call=initial==dict(action='locate')
    expected=2 if mode=='DYNAMIC' and call else 1
    if len(turns)!=expected or r['tool_requests']!=int(call) or bool(r['tool'])!=call:raise ValueError('dispatch mismatch')
    final=strict(turns[-1]['raw']['text'])
    answer=final['semantic_answer'] if final and final['action']=='answer' else None
    if r['semantic_answer']!=answer or (r['reason'] is None)!=(answer is not None):raise ValueError('cached parse mismatch')
    if r['action']!=initial:raise ValueError('cached action mismatch')
    cost=r['cost']
    for key in ('generated_tokens','input_tokens','visual_tokens','elapsed_seconds','generation_seconds'):
        if cost[key]!=sum(t['raw'][key] for t in turns):raise ValueError('component total mismatch')
    images=sum(sum(part['type']=='image' for h in t['history'] if isinstance(h['content'],list) for part in h['content']) for t in turns)
    if cost['image_encodings']!=images or images>3 or cost['generated_tokens']>256:raise ValueError('budget mismatch')
    if mode=='DYNAMIC' and turns[0]['raw']['generated_tokens']>32:raise ValueError('decision budget')
    if any(t['raw']['input_tokens']+t['raw']['generated_tokens']>8192 for t in turns):raise ValueError('context limit')
    return answer


def audit_run(path,p,items):
    path=Path(path);state=json.loads((path/'status.json').read_text());cfg=json.loads((path/'config.json').read_text())
    raw=read_jsonl(path/'raw.jsonl')
    if state['status']!='complete' or state['raw_sha256']!=sha256(path/'raw.jsonl'):raise ValueError('incomplete/changed raw')
    if cfg['protocol_sha256']!=sha256(ART/'protocol.json') or cfg['adapter']!=checkpoint_identity(cfg['adapter']['path']):raise ValueError('model/protocol changed')
    expected={(r['question_id'],m) for r in items for m in cfg['modes']}
    indexed={(r['question_id'],r['mode']):r for r in raw}
    if set(indexed)!=expected or len(raw)!=len(expected) or state['completed']!=len(expected):raise ValueError('raw denominator mismatch')
    source=cfg['provenance']['source_sha256']
    for name,digest in source.items():
        if sha256(path/'source_snapshot'/name)!=digest:raise ValueError('source snapshot mismatch')
    for name,digest in p['frozen_sources'].items():
        if source[Path(name).name]!=digest:raise ValueError('runtime source differs from freeze')
    provider=Cache(p)
    for item in items:
        for mode in cfg['modes']:
            r=indexed[item['question_id'],mode];reparse(r)
            if r['question_version']!=item['question_version'] or r['image_sha256']!=item['image_sha256']:raise ValueError('question identity')
            history=[first_turn(item['image'],item['question'],direct=mode=='C0')]
            if mode!='FIXED' and r['turns'][0]['history']!=history:raise ValueError('first-turn input leak/mismatch')
            if r['tool']:
                tool=r['tool']
                if tool['execution_mode']=='cache_replay':
                    actual=provider(item['image'],item['question'])
                    for k in actual:
                        if k!='dispatch_seconds' and tool[k]!=actual[k]:raise ValueError('tool cache identity')
                else:
                    if sha256(tool['actual_record'])!=tool['actual_sha256']:raise ValueError('actual tool changed')
                    live=json.loads(Path(tool['actual_record']).read_text());t=live['tool'];v=live['view']
                    if live['image_sha256']!=item['image_sha256'] or live['question']!=item['question']:raise ValueError('live input identity')
                    status='ok' if t['status']=='ok' and not v.get('fallback',True) else 'unavailable'
                    if tool['status']!=status or tool['current_backend_calls']!=len(t['calls']) or tool['current_backend_seconds']!=t['elapsed_seconds'] or tool['cache_hits']!=0:raise ValueError('live accounting mismatch')
                    if status=='ok' and (tool['view_path']!=v['image'] or tool['view_sha256']!=sha256(v['image']) or v['image_sha256']!=tool['view_sha256']):raise ValueError('live V3 pixels changed')
                if r['turns'][-1]['history']!=tool_history(item['image'],item['question'],tool):raise ValueError('tool history mismatch')
    return cfg,raw


def metrics(gold,records):
    index={r['question_id']:r for r in records};groups=defaultdict(list);pairs=defaultdict(list);details=[];status=Counter()
    for row in gold:
        r=index[row['question_id']];a=reparse(r);correct=int(a==row['semantic_answer'])
        groups[row['source_group']].append(correct);pairs[row['source_group']].append(correct)
        status['format_failure' if a is None else ('unknown' if a=='unknown' else 'answered')]+=1
        details.append(dict(sample_id=row['question_id'],correct=correct))
    if any(len(v)!=2 for v in pairs.values()):raise ValueError('incomplete pair')
    good=sum(d['correct'] for d in details);pairgood=sum(all(v) for v in pairs.values())
    m=dict(n=len(gold),correct=good,accuracy=good/len(gold),accuracy_ci95=bootstrap(groups),
        pair_n=len(pairs),pair_correct=pairgood,pair_accuracy=pairgood/len(pairs),pair_ci95=bootstrap({k:[int(all(v))] for k,v in pairs.items()}),status_counts=dict(status))
    m['frames']={f:dict(n=len(rr),correct=sum(index[r['question_id']]['semantic_answer']==r['semantic_answer'] for r in rr)) for f in ('body','screen') if (rr:=[r for r in gold if r['frame']==f])}
    m['body_recall']={s:dict(n=len(rr),correct=sum(index[r['question_id']]['semantic_answer']==s for r in rr),recall=sum(index[r['question_id']]['semantic_answer']==s for r in rr)/len(rr) if rr else None) for s in ('left','right') for rr in [[r for r in gold if r['frame']=='body' and r['semantic_answer']==s]]}
    m['cost']={k:sum(r['cost'][k] for r in records) for k in ('generated_tokens','input_tokens','visual_tokens','elapsed_seconds','generation_seconds','image_encodings','action_tokens','answer_tokens','decision_tokens')}
    m['cost']['peak_gpu_bytes']=max(r['cost']['peak_gpu_bytes'] for r in records)
    tt=[r['tool'] for r in records if r['tool']]
    m['tools']=dict(requests=len(tt),autonomous_calls=len(tt) if records[0]['mode']=='DYNAMIC' else 0,
        call_rate=len(tt)/len(records),success=sum(t['status']=='ok' for t in tt),unavailable=sum(t['status']=='unavailable' for t in tt),
        failure_reasons=dict(Counter(t['failure_kind'] for t in tt if t['status']!='ok')),
        cache_hits=sum(t['cache_hits'] for t in tt),current_backend_calls=sum(t['current_backend_calls'] for t in tt),
        historical_backend_calls=sum(t['historical_backend_calls'] for t in tt),
        historical_backend_seconds=sum(t['historical_backend_seconds'] for t in tt),
        replay_dispatch_seconds=sum(t['dispatch_seconds'] for t in tt),
        called_correct=sum(index[r['question_id']]['semantic_answer']==r['semantic_answer'] for r in gold if index[r['question_id']]['tool']))
    unique_history={t['execution_key']:t for t in tt if t['execution_mode']=='cache_replay'}
    m['tools'].update(unique_historical_executions=len(unique_history),
        unique_historical_backend_calls=sum(t['historical_backend_calls'] for t in unique_history.values()),
        unique_historical_backend_seconds=sum(t['historical_backend_seconds'] for t in unique_history.values()),
        historical_cost_note='historical_backend_* sums are replay-equivalent per-request components; unique_historical_* deduplicate actual cached executions within this cell/subset')
    return m,details


def pipeline_costs(run):
    """Separate measured model/optimizer wall time, replay and new backend work."""
    run=Path(run)
    training={name:json.loads((stage_directory(run,name)/'training.json').read_text())
              for name in ('training_smoke','training')}
    inference={};historical={};replays=[];actual=[]
    inference_names=('smoke','teacher','smoke_reload','evaluation_V640','evaluation_Agent','live_Agent')
    for name in inference_names:
        rows=read_jsonl(stage_directory(run,name)/'raw.jsonl')
        totals={k:sum(r['cost'][k] for r in rows) for k in
                ('input_tokens','visual_tokens','generated_tokens','action_tokens','answer_tokens','decision_tokens','image_encodings','elapsed_seconds','generation_seconds')}
        totals.update(units=len(rows),peak_gpu_bytes=max(r['cost']['peak_gpu_bytes'] for r in rows))
        inference[name]=totals
        for r in rows:
            tool=r['tool']
            if tool is None:continue
            if tool['execution_mode']=='cache_replay':
                replays.append(tool);key=tool['execution_key']
                if key in historical and historical[key]['execution_sha256']!=tool['execution_sha256']:raise ValueError('historical cache identity collision')
                historical[key]=tool
            elif tool['execution_mode']=='actual_on_demand':actual.append(dict(tool,mode=r['mode'],stage=name))
            else:raise ValueError('unregistered tool execution mode')
    completed=json.loads((run/'status.json').read_text())['completed']
    gpu_names=set(inference_names)|set(training)
    walls={r['stage']:r['wall_seconds'] for r in completed if r['stage'] in gpu_names and r['exit_code']==0}
    if set(walls)!=gpu_names:raise ValueError('incomplete GPU process cost coverage')
    return dict(training=training,inference=inference,gpu_process_wall_seconds=walls,
        gpu_process_wall_seconds_total=sum(walls.values()),gpu_process_wall_hours_total=sum(walls.values())/3600,
        gpu_wall_note='GPU-intended child process wall time, including loading, CPU tool waits and saving; not CUDA kernel time or online latency',
        cached_tools=dict(current_replay_requests=len(replays),unique_historical_executions=len(historical),
            unique_historical_backend_calls=sum(t['historical_backend_calls'] for t in historical.values()),
            unique_historical_backend_seconds=sum(t['historical_backend_seconds'] for t in historical.values()),
            replay_equivalent_backend_calls=sum(t['historical_backend_calls'] for t in replays),
            replay_equivalent_backend_seconds=sum(t['historical_backend_seconds'] for t in replays),
            current_replay_dispatch_seconds=sum(t['dispatch_seconds'] for t in replays),current_backend_executions=0),
        newly_executed_tools=dict(requests=len(actual),forced_requests=sum(t['mode']=='FIXED' for t in actual),
            autonomous_requests=sum(t['mode']=='DYNAMIC' for t in actual),backend_calls=sum(t['current_backend_calls'] for t in actual),
            backend_seconds=sum(t['current_backend_seconds'] for t in actual),dispatch_seconds=sum(t['dispatch_seconds'] for t in actual),
            counts_by_stage={n:dict(forced=sum(t['stage']==n and t['mode']=='FIXED' for t in actual),autonomous=sum(t['stage']==n and t['mode']=='DYNAMIC' for t in actual)) for n in ('smoke','smoke_reload','live_Agent')}),
        evidence_verified=False)


def report(run):
    run=Path(run).resolve();p=protocol();all_items=read_jsonl(ART/'inputs.jsonl')
    items=[r for r in all_items if r['split'] in ('calibration','old_dev','new_eval')]
    if len(items)!=490:raise ValueError('expected490 questions')
    labels={r['question_id']:r for r in read_jsonl(Path(p['questions'])/'supervision.jsonl')}
    gold=[]
    for item in items:
        label=labels[item['question_id']]
        if not label['accepted'] or label['question_version']!=item['question_version']:raise ValueError('invalid gold')
        gold.append(dict(item,semantic_answer=label['semantic_answer'],sample_id=item['question_id']))
    cells={};configs={}
    for name in ('V640','Agent'):
        cfg,raw=audit_run(run/('evaluation_'+name),p,items);configs[name]=cfg
        for mode in ('C0','FIXED','DYNAMIC'):cells[name+'/'+mode]={r['question_id']:r for r in raw if r['mode']==mode}
    if configs['V640']['adapter']!=p['initial_adapter']:raise ValueError('wrong initial checkpoint')
    training=json.loads((stage_directory(run,'training')/'training.json').read_text())
    if configs['Agent']['loaded_lora_sha256']!=training['final_trainable_sha256']:raise ValueError('wrong Agent checkpoint')
    from .visual_agent_training import verify
    training_audit=verify(stage_directory(run,'training'))
    live_summary={}
    for name in ('smoke','smoke_reload','live_Agent'):
        live_cfg,rr=audit_run(stage_directory(run,name),p,[r for r in all_items if r['question_id'] in p['smoke_ids']])
        live_summary[name]=dict(adapter=live_cfg['adapter'],scope='fixed train integration check; smoke_reload uses disposable adapter',modes={})
        for mode in ('C0','FIXED','DYNAMIC'):
            subset=[r for r in rr if r['mode']==mode];tt=[r['tool'] for r in subset if r['tool']]
            live_summary[name]['modes'][mode]=dict(questions=len(subset),requests=len(tt),
                autonomous_calls=len(tt) if mode=='DYNAMIC' else 0,forced_calls=len(tt) if mode=='FIXED' else 0,
                current_backend_calls=sum(t['current_backend_calls'] for t in tt),current_backend_seconds=sum(t['current_backend_seconds'] for t in tt),
                cache_hits=sum(t['cache_hits'] for t in tt),status=dict(Counter(t['status'] for t in tt)))
    partitions={s:[r for r in gold if r['split']==s] for s in ('calibration','old_dev','new_eval')}
    for name,reserve in [('old_dev_original80',False),('old_dev_added20',True)]:
        partitions[name]=[r for r in gold if r['split']=='old_dev' and ('reserve_pairs.jsonl' in labels[r['question_id']]['label_origin'])==reserve]
    results={};comparisons={}
    compare=[('Agent/FIXED','Agent/DYNAMIC'),('Agent/C0','Agent/DYNAMIC')]
    compare += [('V640/'+m,'Agent/'+m) for m in ('C0','FIXED','DYNAMIC')]
    compare += [(n+'/C0',n+'/FIXED') for n in ('V640','Agent')]
    for split,subset in partitions.items():
        results[split]={};details={};comparisons[split]={}
        for key,rr in cells.items():results[split][key],details[key]=metrics(subset,[rr[r['question_id']] for r in subset])
        for a,b in compare:
            comparisons[split][a+'__'+b]=dict(**transitions(subset,details[a],details[b]),pairs=pair_transition(subset,details[a],details[b]))
    out=ART/'results';out.mkdir(parents=True,exist_ok=False)
    write_json(out/'metrics.json',dict(cells=results,comparisons=comparisons,bootstrap=dict(unit='source_group',repetitions=2000,seed=20260920),evidence_verified=False))
    write_json(out/'live_summary.json',live_summary)
    write_json(out/'pipeline_costs.json',pipeline_costs(run))
    write_json(out/'verification.json',dict(status='passed',answers=2940,cells=6,questions=490,training=training_audit,source_snapshots=True,strict_raw_reparse=True))
    write_json(ART/'model_index.json',dict(base_model=p['model'],base_revision=p['model_download']['resolved_revision'],
        initial=p['initial_adapter'],Agent=checkpoint_identity(stage_directory(run,'training')/'adapter'),training=training,
        storage='NAS transfer-required adapter and full runs; compact evidence in Git',evidence_verified=False))
    # Byte-for-byte compact evidence; weights and snapshots remain in the full run.
    copied={}
    for folder,names in {
        'teacher':['raw.jsonl','config.json','status.json'],
        'dataset':['examples.jsonl','opportunities.json'],
        'training':['training.json','steps.jsonl','initialization.json','verification.json','config.json','status.json'],
        'training_smoke':['training.json','steps.jsonl','examples.jsonl','initialization.json','verification.json','config.json','status.json'],
        **{n:['raw.jsonl','config.json','status.json'] for n in ('smoke','smoke_reload','live_Agent','evaluation_V640','evaluation_Agent')}
    }.items():
        dest=ART/'completed'/folder;dest.mkdir(parents=True,exist_ok=True)
        for name in names:
            source=stage_directory(run,folder)/name
            copied[str((dest/name).relative_to(ART))]=copy_preserved(source,dest/name)
    for folder in ('smoke','smoke_reload','live_Agent'):
        for source in stage_directory(run,folder).glob('actual_tool_*/raw.json'):
            relative=source.relative_to(stage_directory(run,folder));dest=ART/'completed'/folder/relative
            copied[str(dest.relative_to(ART))]=copy_preserved(source,dest)
    write_json(ART/'compact_manifest.json',dict(files=copied,full_run=str(run),evidence_verified=False))
    write_page(out,gold,cells)
    lines=['# V640 起点的 V3 选择性视觉工具 SFT Agent','',
        '用途：报告本轮完整训练及六组开发评价；结合 metrics.json、raw 和逐题页核验。',
        '', '本轮只训练一次、取最终 checkpoint。数据为 user_confirmed_20261023；evidence_verified=false，全部是有历史暴露的单种子开发实验。','',
        '|划分|检查点/模式|正确/题数|两题均正确/源图|自主调用/工具请求|格式失败|','|---|---|---|---|---|---|']
    for split,values in results.items():
        for name,m in values.items():lines.append(f"|{split}|{name}|{m['correct']}/{m['n']}|{m['pair_correct']}/{m['pair_n']}|{m['tools']['autonomous_calls']}/{m['tools']['requests']}|{m['status_counts'].get('format_failure',0)}|")
    lines+=['','|划分|比较|纠错/致错|单题差及95%区间|配对差及95%区间|','|---|---|---|---|---|']
    for split in ('old_dev','new_eval'):
        for name,c in comparisons[split].items():lines.append(f"|{split}|{name}|{c['wrong_to_right']}/{c['right_to_wrong']}|{c['net_accuracy_change']:.4f} {c['net_change_ci95']}|{c['pairs']['net_accuracy_change']:.4f} {c['pairs']['net_change_ci95']}|")
    lines+=['','源图配对bootstrap 2000次，seed=20260920；区间探索性，不以不显著宣称等效。',
        'C0增加禁止调用一句，仍使用相同动作/答案schema；动态首轮32 token，C0最多256 token。FIXED与DYNAMIC使用同一规范化调用历史和真实V3；提示/预算差异可能影响回答，分差不能全部归为策略能力。',
        '没有额外SFT控制，未单独隔离动作监督的因果贡献。缓存后端耗时属于历史成本，当前模型时间与组件之和不是在线延迟。失败始终保留主分母。',
        '完整类别召回、组件成本、工具失败原因及全部比较在metrics.json；训练轨迹、机会统计和权重位于completed及model_index.json。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'manifest.json',dict(files={f.name:sha256(f) for f in out.iterdir() if f.is_file()}))


def write_page(out,gold,cells):
    cards=[]
    for row in gold:
        qid=row['question_id'];truth=row['semantic_answer']
        outcomes={k:r[qid]['semantic_answer']==truth for k,r in cells.items()}
        change=lambda base:'improve' if outcomes['Agent/DYNAMIC'] and not outcomes[base] else 'harm' if outcomes[base] and not outcomes['Agent/DYNAMIC'] else 'same'
        tool=cells['Agent/FIXED'][qid]['tool'];images=[('原图',row['image'])]
        if tool['status']=='ok':images.append(('实际V3（FIXED；DYNAMIC仅在请求后可见）',tool['view_path']))
        pics=''.join('<figure><figcaption>'+title+'</figcaption><img loading="lazy" src="'+quote(os.path.relpath(path,out))+'"></figure>' for title,path in images)
        records={k:dict(action=r[qid]['action'],tool_status=r[qid]['tool']['status'] if r[qid]['tool'] else '未调用',answer=r[qid]['semantic_answer'],correct=outcomes[k],raw=[t['raw']['text'] for t in r[qid]['turns']]) for k,r in cells.items()}
        calls=str(cells['Agent/DYNAMIC'][qid]['tool_requests'])
        cards.append('<article data-c0="'+change('Agent/C0')+'" data-fixed="'+change('Agent/FIXED')+'" data-split="'+row['split']+'" data-call="'+calls+'"><h3>'+html.escape(qid)+'</h3><p>'+html.escape(row['question'])+'；标签 '+truth+'</p><div class="imgs">'+pics+'</div><pre>'+html.escape(json.dumps(records,ensure_ascii=False,indent=2))+'</pre></article>')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>V3 Agent逐题核验</title><style>body{font:16px sans-serif;margin:24px}article{border-top:1px solid #aaa;padding:12px}.imgs{display:flex}figure{width:45%;margin:8px}img{max-width:100%;max-height:350px}pre{white-space:pre-wrap}</style><h1>V3 Agent逐题核验</h1><p>开发实验；evidence_verified=false。动态相对本模型C0或FIXED的纠错/致错。</p><a href="metrics.json">完整指标与成本</a><select id="base"><option value="c0">比较C0</option><option value="fixed">比较FIXED</option></select><select id="change"><option value="all">全部变化</option><option value="improve">纠错</option><option value="harm">致错</option><option value="same">不变</option></select><select id="split"><option value="all">全部划分</option><option>calibration</option><option>old_dev</option><option>new_eval</option></select><select id="call"><option value="all">全部动作</option><option value="1">自主调用</option><option value="0">未调用</option></select>'''+''.join(cards)+'''<script>function filter(){document.querySelectorAll('article').forEach(x=>x.hidden=(change.value!=='all'&&x.dataset[base.value]!==change.value)||(split.value!=='all'&&x.dataset.split!==split.value)||(call.value!=='all'&&x.dataset.call!==call.value))}document.querySelectorAll('select').forEach(x=>x.onchange=filter)</script></html>'''
    (out/'review.html').write_text(page)
