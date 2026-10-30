"""Offline reward diagnosis and calibration-only pilot reporting.

Called by reward_pilot diagnose/report. Reads immutable raw and accepted labels;
writes compact, source-bound metrics, teacher classifications and review HTML.
No offline sensitivity is represented as a newly sampled policy outcome.
"""
from collections import Counter,defaultdict
import html
import json
import os
from pathlib import Path
from urllib.parse import quote
import numpy as np
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT,ART,PARENT,read_protocol,Replay
from .pipeline_v1 import MODES,FORCED_PREFIX
from .visual_agent_dialogue import first_turn,tool_history
from .visual_agent_report import strict,reparse,metrics,copy_preserved
from .paired_report import transitions
from .overlay_report import pair_transition
from .visual_sft_eval import checkpoint_identity
from .reward_pilot import PILOT,FORMAL,read_pilot


def normalized(values):
    a=np.asarray(values,dtype=np.float32);std=float(a.std(ddof=1))
    return ((a-a.mean())/(std+1e-4)).tolist(),std


def parsed(record):
    obj=strict(record['turns'][-1]['raw']['text'])
    return obj.get('semantic_answer') if obj and obj.get('action')=='answer' else None


def teacher_category(direct,fixed,gold):
    a,b=parsed(direct),parsed(fixed)
    if fixed['tool']['status']!='ok':return 'tool_unavailable'
    if a is None and b==gold:return 'direct_format_failure_fixed_correct'
    if a!=gold and b==gold:return 'direct_content_wrong_fixed_correct'
    if a==gold and b==gold:return 'both_correct'
    if a!=gold and b!=gold:return 'both_wrong'
    return 'direct_correct_fixed_wrong'


def diagnose():
    p=read_protocol();out=PILOT/'diagnosis';out.mkdir(parents=True,exist_ok=False)
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    rawpath=FORMAL/'rl/rollouts.jsonl';train=json.loads((FORMAL/'rl/training.json').read_text())
    if sha256(rawpath)!=train['rollouts_sha256']:raise ValueError('RL raw changed')
    rows=read_jsonl(rawpath);steps=read_jsonl(FORMAL/'rl/steps.jsonl')
    if len(rows)!=5120 or len(steps)!=320:raise ValueError('formal denominator')
    windows=[];groups=[]
    for offset in range(0,len(rows),4):
        rr=rows[offset:offset+4]
        if len({r['question_id'] for r in rr})!=1 or [r['rollout'] for r in rr]!=[0,1,2,3]:raise ValueError('invalid rollout group')
        correct=[int(parsed(r)==labels[r['question_id']]) for r in rr]
        calls=[r['tool_requests'] for r in rr]
        old=[c-.02*k for c,k in zip(correct,calls)]
        olda,std=normalized(old);newa,newstd=normalized(correct)
        for r,c,reward,a in zip(rr,correct,old,olda):
            if r['reward']!=reward or abs(r['advantage']-a)>2e-5:raise ValueError('reward/advantage mismatch')
            if r['semantic_answer']!=parsed(r):raise ValueError('cached answer mismatch')
        kind='all_correct' if all(correct) else 'all_wrong' if not any(correct) else 'mixed_correctness'
        groups.append(dict(question_id=rr[0]['question_id'],step=rr[0]['optimizer_step'],kind=kind,
            mixed_actions=bool(any(calls) and not all(calls)),calls=calls,correct=correct,
            old_reward=old,old_advantages=olda,no_penalty_advantages=newa,
            old_std=std,no_penalty_std=newstd,
            format_failures=sum(parsed(r) is None for r in rr),
            unavailable=sum(bool(r['tool']) and r['tool']['status']!='ok' for r in rr)))
    for start in range(1,321,32):
        gg=[g for g in groups if start<=g['step']<start+32];ss=steps[start-1:start+31]
        bucket={}
        for kind in ('all_correct','all_wrong','mixed_correctness'):
            chosen=[g for g in gg if g['kind']==kind];byaction={}
            for call in (0,1):
                triples=[(g['old_reward'][j],g['old_advantages'][j],g['no_penalty_advantages'][j]) for g in chosen for j,k in enumerate(g['calls']) if k==call]
                byaction[str(call)]=dict(n=len(triples),means=np.mean(triples,axis=0).tolist() if triples else None)
            bucket[kind]=dict(groups=len(chosen),mixed_action_groups=sum(g['mixed_actions'] for g in chosen),by_action=byaction)
        n=len(gg)*4;calls=sum(sum(g['calls']) for g in gg)
        windows.append(dict(first_step=start,last_step=start+31,rollouts=n,calls=calls,call_rate=calls/n,
            correct=sum(sum(g['correct']) for g in gg),format_failures=sum(g['format_failures'] for g in gg),
            unavailable=sum(g['unavailable'] for g in gg),mixed_action_groups=sum(g['mixed_actions'] for g in gg),
            zero_variance_groups=sum(g['old_std']==0 for g in gg),no_penalty_zero_variance_groups=sum(g['no_penalty_std']==0 for g in gg),
            mean_kl=float(np.mean([s['mean_kl'] for s in ss])),mean_gradient_norm=float(np.mean([s['gradient_norm'] for s in ss])),
            mean_clip_fraction=float(np.mean([s['clip_fraction'] for s in ss])),by_correctness=bucket))
    write_jsonl(out/'groups.jsonl',groups);write_json(out/'windows.json',windows)
    teacher=PARENT/'artifacts/visual_agent_sft_v1/completed/teacher'
    tstate=json.loads((teacher/'status.json').read_text());traw=teacher/'raw.jsonl'
    if tstate['raw_sha256']!=sha256(traw):raise ValueError('teacher raw changed')
    index={(r['question_id'],r['mode']):r for r in read_jsonl(traw)}
    examples=read_jsonl(p['dataset']);oldcalls={r['question_id']:r['call'] for r in examples if r['task']=='decision'}
    teacher_rows=[]
    for qid,call in oldcalls.items():
        a,b=index[qid,'C0'],index[qid,'FIXED'];category=teacher_category(a,b,labels[qid])
        teacher_rows.append(dict(question_id=qid,old_call_target=call,category=category,
            direct=parsed(a),fixed=parsed(b),tool_status=b['tool']['status'],
            fair_interface_verified=False,requires_new_fair_teacher=call))
    write_jsonl(out/'teacher_classification.jsonl',teacher_rows)
    counts=dict(Counter(r['category'] for r in teacher_rows));positive=dict(Counter(r['category'] for r in teacher_rows if r['old_call_target']))
    mixed=[g for g in groups if g['mixed_actions']]
    result=dict(windows=windows,teacher_counts=counts,positive_teacher_counts=positive,
        mixed_action_group_types=dict(Counter(g['kind'] for g in mixed)),
        sources={str(rawpath):sha256(rawpath),str(traw):sha256(traw),p['dataset']:sha256(p['dataset'])},
        note='Offline fixed-trajectory sensitivity only. Format-failed direct path cannot be counterfactually repaired.',evidence_verified=False)
    write_json(out/'summary.json',result)
    lines=['# 调用奖励与教师离线诊断','','用途：基于已保存轨迹复算训练信号；不是新策略评价。',
        '', '|更新窗口|调用/轨迹|正确|混合动作组|原零方差组|无惩罚零方差组|','|---|---:|---:|---:|---:|---:|']
    for w in windows:lines.append(f"|{w['first_step']}–{w['last_step']}|{w['calls']}/{w['rollouts']}|{w['correct']}|{w['mixed_action_groups']}|{w['zero_variance_groups']}|{w['no_penalty_zero_variance_groups']}|")
    lines+=['','旧教师类别：`'+json.dumps(counts,ensure_ascii=False)+'`','', '旧调用正例类别：`'+json.dumps(positive,ensure_ascii=False)+'`','',
        '修订规则：统一有效直答接口下，只有工具真实纠错支持调用正例；两边均正确不施加反调用奖励；两边均错误不指定最优动作。旧格式失败无法推断修复接口后的答案，不能补造新教师。',
        '工具unavailable不等于全部定位错误；返回ok也不保证几何正确。本轮不新增人工标注或将缓存状态当定位真值。',
        '全对或全错的混合动作组：无惩罚时任务奖励没有方差，原惩罚则提供反调用方向。仍不能仅凭这一机制认定它解释全部零调用。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return dict(output=str(out),teacher_positive=positive,mixed_action_group_types=result['mixed_action_group_types'])


def verify_eval(path,p,items,checkpoint):
    state=json.loads((path/'status.json').read_text());cfg=json.loads((path/'config.json').read_text())
    if state['status']!='complete' or state['raw_sha256']!=sha256(path/'raw.jsonl'):raise ValueError('incomplete evaluation')
    rows=read_jsonl(path/'raw.jsonl');expected={(r['question_id'],m) for r in items for m in MODES}
    if len(rows)!=318 or {(r['question_id'],r['mode']) for r in rows}!=expected:raise ValueError('evaluation denominator')
    if cfg['protocol_sha256']!=sha256(PILOT/'protocol.json') or cfg['adapter']!=checkpoint_identity(checkpoint):raise ValueError('evaluation identity')
    for name,digest in cfg['provenance']['source_sha256'].items():
        if sha256(path/'source_snapshot'/name)!=digest:raise ValueError('snapshot changed')
    provider=Replay(p);byid={r['question_id']:r for r in items}
    for r in rows:
        reparse(r);item=byid[r['question_id']]
        if r['question_version']!=item['question_version'] or r['image_sha256']!=item['image_sha256']:raise ValueError('input identity')
        if r['mode']!='FIXED' and r['turns'][0]['history']!=[first_turn(item['image'],item['question'],direct=r['mode']=='C0_FORCED_ANSWER')]:raise ValueError('prompt differs')
        if r['mode']=='C0_FORCED_ANSWER' and r['turns'][0]['raw']['forced_prefix']!=FORCED_PREFIX:raise ValueError('forced prefix differs')
        if r['tool']:
            expected_tool=provider(item['image'],item['question'])
            for k,v in expected_tool.items():
                if k!='dispatch_seconds' and r['tool'][k]!=v:raise ValueError('tool observation differs '+k)
            if r['turns'][-1]['history']!=tool_history(item['image'],item['question'],r['tool']):raise ValueError('tool history differs')
    return cfg,rows


def report(run):
    p=read_pilot();run=Path(run);out=PILOT/'results';out.mkdir(parents=True,exist_ok=False)
    items=[r for r in read_jsonl(ART/'inputs.jsonl') if r['split']=='calibration']
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    gold=[dict(r,semantic_answer=labels[r['question_id']]['semantic_answer'],sample_id=r['question_id']) for r in items]
    ids={r['question_id'] for r in items};cells={};sources={};training={};failures={}
    oldout=ART/'results'
    if not json.loads((oldout/'verification.json').read_text())['baseline_identity_reused']:raise ValueError('old baseline not verified')
    oldmanifest=json.loads((oldout/'source_manifest.json').read_text())
    for entry,modes in [('Agent',['C0_FORCED_ANSWER']),('Agent_historical_fixed_dynamic',['FIXED','DYNAMIC'])]:
        record=oldmanifest[entry];path=Path(record['path'])
        if sha256(path/'raw.jsonl')!=record['raw_sha256']:raise ValueError('baseline changed')
        for mode in modes:cells['Agent/'+mode]={r['question_id']:r for r in read_jsonl(path/'raw.jsonl') if r['question_id'] in ids and r['mode']==mode}
        sources[entry]=record
    baseline_cfg=json.loads((FORMAL/'forced_Agent/config.json').read_text())
    for arm in ('cost','acc'):
        tp=run/('train_'+arm);ep=run/('eval_'+arm)
        if (tp/'training.json').exists():training[arm]=json.loads((tp/'training.json').read_text())
        if not (ep/'status.json').exists() or json.loads((ep/'status.json').read_text())['status']!='complete':
            failures[arm]='No complete evaluation; not scored';continue
        t=training[arm]
        if t['optimizer_steps']!=16 or t['rollouts']!=256 or not t['effective_update'] or t['initial_trainable_sha256']!=p['initial_trainable_sha256'] or t['final_reference_sha256']!=p['initial_trainable_sha256']:raise ValueError('training identity/budget/update')
        from .pipeline_training import saved_hash
        init=json.loads((tp/'initialization.json').read_text())
        if saved_hash(tp/'adapter/adapter_model.safetensors',init['trainable_parameter_order'])!=t['final_trainable_sha256']:raise ValueError('adapter serialization')
        if sha256(tp/'rollouts.jsonl')!=t['rollouts_sha256'] or sha256(tp/'steps.jsonl')!=t['steps_sha256']:raise ValueError('training raw changed')
        rr=read_jsonl(tp/'rollouts.jsonl')
        if [r['question_id'] for r in rr]!=[k for k in p['train_order'] for _ in range(4)]:raise ValueError('train order changed')
        for offset in range(0,len(rr),4):
            group=rr[offset:offset+4];rew=[int(parsed(r)==labels[r['question_id']]['semantic_answer'])-(.02 if arm=='cost' else 0)*r['tool_requests'] for r in group]
            adv,_=normalized(rew)
            if any(r['reward']!=v or abs(r['advantage']-a)>2e-5 for r,v,a in zip(group,rew,adv)):raise ValueError('pilot reward differs')
        cfg,rows=verify_eval(ep,p,items,tp/'adapter')
        for key in ('python','packages','model_metadata_sha256','weight_files'):
            if cfg['provenance'][key]!=baseline_cfg['provenance'][key]:raise ValueError('baseline environment differs '+key)
        if cfg['generation_config']!=baseline_cfg['generation_config']:raise ValueError('baseline decode differs')
        for mode in MODES:cells[arm+'/'+mode]={r['question_id']:r for r in rows if r['mode']==mode}
        sources[arm]=dict(path=str(ep),raw_sha256=sha256(ep/'raw.jsonl'),adapter=cfg['adapter'])
        for stage in (tp,ep):
            for source in stage.glob('*.json*'):
                if source.name=='sampled.jsonl':continue
                copy_preserved(source,PILOT/'completed'/stage.name/source.name)
    result={};details={}
    for key,index in cells.items():
        if set(index)!=ids:raise ValueError('missing calibration question')
        result[key],details[key]=metrics(gold,[index[r['question_id']] for r in gold])
    comparisons={}
    pairs=[('Agent/DYNAMIC',a+'/DYNAMIC') for a in ('cost','acc')]+[('cost/DYNAMIC','acc/DYNAMIC')]
    pairs +=[(a+'/'+m,a+'/DYNAMIC') for a in ('Agent','cost','acc') for m in ('FIXED','C0_FORCED_ANSWER')]
    for a,b in pairs:
        if a in details and b in details:comparisons[a+'__'+b]=dict(**transitions(gold,details[a],details[b]),pairs=pair_transition(gold,details[a],details[b]))
    write_json(out/'metrics.json',dict(cells=result,comparisons=comparisons,failures=failures,training=training,evidence_verified=False))
    write_json(out/'source_manifest.json',sources)
    # Independent integer recount from raw strings, no cached metric/detail use.
    independent={}
    for key,index in cells.items():
        bits={r['question_id']:int(parsed(index[r['question_id']])==r['semantic_answer']) for r in gold}
        grouped=defaultdict(list)
        for r in gold:grouped[r['source_group']].append(bits[r['question_id']])
        counts=dict(correct=sum(bits.values()),pair_correct=sum(all(v) for v in grouped.values()))
        if any(counts[k]!=result[key][k] for k in counts):raise ValueError('independent integer recount')
        independent[key]=counts
    write_json(out/'independent_recount.json',dict(status='passed',cells=independent))
    lines=['# 准确率优先的小规模奖励对照','','用途：报告固定一次64题训练、53对校准实验；不作稳定提升或独立泛化结论。','',
        '|检查点/模式|正确/106|两题均正确/53|工具请求|','|---|---:|---:|---:|']
    for k,m in result.items():lines.append(f"|{k}|{m['correct']}|{m['pair_correct']}|{m['tools']['requests']}|")
    lines+=['','未完成项：'+json.dumps(failures,ensure_ascii=False),'',
        '只有最终checkpoint；无dev调参，无调用正奖励；缓存组件时间不是实际在线端到端延迟。',
        '16步对照只能判断早期训练信号，不能证明320步长期避免零调用。全部区间为开发探索性区间。']
    if 'acc/DYNAMIC' in result and 'cost/DYNAMIC' in result:
        a,b=result['acc/DYNAMIC'],result['cost/DYNAMIC'];diff=a['pair_correct']-b['pair_correct']
        if a['tools']['requests']>0 and diff>0:
            recommendation='下一项建议：以无惩罚奖励进行预登记正式对照；本轮样本不足以证明稳定收益，不自动执行。'
        elif a['tools']['requests']>0 and diff<0:
            recommendation='下一项建议：统一有效直答接口重新构建工具纠错教师；调用增加尚未转化为配对增益，不自动执行。'
        else:
            recommendation='下一项建议：统一有效直答接口重建训练集工具纠错机会表，先核实可学习收益，不自动增加RL训练。'
    else:recommendation='下一项建议：先解决记录中的资源或运行失败，完成同一预登记对照；不解释未运行成绩。'
    lines+=['',recommendation]
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    cards=[]
    for r in gold:
        qid=r['question_id'];truth=r['semantic_answer'];a=cells.get('acc/DYNAMIC',{}).get(qid);b=cells.get('cost/DYNAMIC',{}).get(qid)
        change='unavailable' if not a or not b else 'improve' if parsed(a)==truth and parsed(b)!=truth else 'harm' if parsed(b)==truth and parsed(a)!=truth else 'same'
        pictures=[('原图',r['image'])];tool=cells['Agent/FIXED'][qid]['tool']
        if tool['status']=='ok':pictures.append(('实际V3观察（仅调用时输入）',tool['view_path']))
        imgs=''.join('<figure><figcaption>'+title+'</figcaption><img loading="lazy" src="'+quote(os.path.relpath(path,out))+'"></figure>' for title,path in pictures)
        answers={k:dict(answer=parsed(v[qid]),call=v[qid]['tool_requests'],raw=[t['raw']['text'] for t in v[qid]['turns']]) for k,v in cells.items()}
        cards.append('<article data-change="'+change+'"><h3>'+html.escape(qid)+'</h3><p>'+html.escape(r['question'])+' 标签 '+truth+'</p>'+imgs+'<details><summary>所有答案和真实原文</summary><pre>'+html.escape(json.dumps(answers,ensure_ascii=False,indent=2))+'</pre></details></article>')
    (out/'review.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>奖励对照核验</title><style>body{font:16px sans-serif;margin:24px}img{max-width:600px;max-height:350px}pre{white-space:pre-wrap}article{border-top:1px solid #aaa}</style><h1>53对校准：R-acc相对R-cost</h1><select id="filter"><option>all</option><option>improve</option><option>harm</option><option>same</option><option>unavailable</option></select>'+''.join(cards)+'<script>document.getElementById("filter").onchange=function(){document.querySelectorAll("article").forEach(a=>a.hidden=this.value!=="all"&&a.dataset.change!==this.value)}</script></html>')
    write_json(out/'verification.json',dict(status='complete' if not failures else 'partial',integer_recount=True,cards=len(gold),failures=failures))
    return dict(output=str(out),failures=failures,recommendation=recommendation)
