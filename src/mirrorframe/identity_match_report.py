"""Audit raw original-image ablation outputs and render a compact review package.

Usage: python -m mirrorframe.identity_match_report. Inputs are completed frozen
M_REP/M_ID runs and accepted gold; outputs metrics, compact raw, HTML and manifest.
"""
import base64
import html
import io
import json
from collections import Counter
from pathlib import Path

from .identity_match import ROOT, partition, verify
from .io import read_jsonl, write_jsonl, write_json, sha256
from .paired_diagnostic import parse

class ObjectPairs(list):
    """Distinguish JSON objects from arrays while retaining duplicate keys."""


def strict_answer(raw):
    try:
        obj=json.loads(raw,object_pairs_hook=ObjectPairs)
        return obj[0][1] if isinstance(obj,ObjectPairs) and len(obj)==1 and obj[0][0]=='semantic_answer' and obj[0][1] in ('left','right','unknown') else None
    except (ValueError,TypeError,IndexError):
        return None

from .paired_report import score, transitions, unique
from .overlay_report import pair_transition


def pct(value):
    return 'NA' if value is None else f'{value:.1%}'


def report():
    protocol=verify();out=ROOT/'results'
    if out.exists():raise FileExistsError('preserve existing report')
    out.mkdir()
    inputs=unique(read_jsonl(ROOT/'eval_inputs.jsonl'));sets=partition();sets['dev']=sets['dev_old']+sets['dev_new']
    relation={r['sample_id']:r['relation'] for r in read_jsonl(ROOT/'subsets.jsonl')}
    for split in ('calibration','dev_old','dev_new','dev'):
        for rel in ('same','opposite'):
            sets[split+'_'+rel]=[r for r in sets[split] if relation[r['sample_id']]==rel]
    groups=['M_REP','M_ID'];pred={};runs={};training={};initial=set();order=None
    for group in groups:
        index=json.loads((ROOT/f'evaluation_{group}.json').read_text());run=Path(index['path'])
        if index['status']!='complete' or index['records']!=306 or sha256(run/'predictions.jsonl')!=index['raw_sha256']:
            raise ValueError('incomplete or changed evaluation')
        config=json.loads((run/'config.json').read_text())
        if config['protocol_sha256']!=sha256(ROOT/'protocol.json'):raise ValueError('evaluation protocol differs')
        rows=read_jsonl(run/'predictions.jsonl');by_id=unique(rows)
        if set(by_id)!=set(inputs):raise ValueError('prediction coverage')
        for sid,p in by_id.items():
            item=inputs[sid]
            if p['model_input']!=dict(question=item['question'],observations={}):raise ValueError('input leak')
            for key in ('image_sha256','prompt_sha256'):
                if p[key]!=item[key]:raise ValueError('input differs')
            if (p['semantic_answer'],p['reason'])!=parse(p['raw']['text']):raise ValueError('raw parse mismatch')
            if p['raw']['generated_tokens']>256:raise ValueError('output budget')
        pred[group]=by_id;runs[group]=dict(path=str(run),config=config,raw_sha256=index['raw_sha256'])
        write_jsonl(out/f'predictions_{group}.jsonl',rows)
        if group!='BASE':
            tr=json.loads((ROOT/f'training_{group}.json').read_text());steps=read_jsonl(Path(tr['path'])/'steps.jsonl')
            if tr['status']!='training_complete' or len(steps)!=1280 or steps[-1]['optimizer_step']!=160:raise ValueError('training incomplete')
            if tr['initial_trainable_sha256']==tr['final_trainable_sha256']:raise ValueError('no update')
            initial.add(tr['initial_trainable_sha256'])
            cur=[(r['sample_id'],r['slot']) for r in steps]
            if order is not None and order!=cur:raise ValueError('training order differs')
            order=cur
            for file,digest in tr['adapter_sha256'].items():
                if sha256(Path(tr['path'])/file)!=digest:raise ValueError('adapter hash')
            for key in ('supervised_tokens','input_tokens','visual_tokens'):
                if sum(r[key] for r in steps)!=tr[key]:raise ValueError('training cost sum')
            if sum(r['optimizer_stepped'] for r in steps)!=160 or sum(r['optimizer_stepped'] and r['learning_rate']>0 for r in steps)!=159:raise ValueError('actual update counts')
            matching=read_jsonl(ROOT/'matched_tokens.jsonl')
            for step,expected in zip(steps,matching):
                if any(step[k]!=expected[k] for k in ('sample_id','slot','supervised_tokens','input_tokens','auxiliary_tokens')):raise ValueError('full training differs from matched tokens')
            training[group]=dict(tr,auxiliary_tokens=sum(r['auxiliary_tokens'] for r in steps))
            write_jsonl(out/f'training_steps_{group}.jsonl',steps)
    if len(initial)!=1:raise ValueError('initializations differ')
    for sid in inputs:
        for key in ('input_tokens','visual_tokens'):
            if len({pred[g][sid]['raw'][key] for g in groups})!=1:raise ValueError('evaluation token inputs differ')
    metrics={};comparisons={};counts={}
    for split,gold in sets.items():
        if split=='train':continue
        metrics[split]={};details={};comparisons[split]={};counts[split]={}
        for g in groups:
            rows=[pred[g][r['sample_id']] for r in gold]
            m,d=score(gold,rows);details[g]=d
            m['correct']=sum(r['correct'] for r in d);m['pair_correct']=round(m['pair_accuracy']*m['pair_n'])
            independent={}
            independent_pairs={}
            for truth in gold:
                answer=strict_answer(pred[g][truth['sample_id']]['raw']['text'])
                ok=int(answer==truth['semantic_answer']);independent[truth['sample_id']]=ok
                independent_pairs.setdefault(truth['pair_id'],[]).append(ok)
            if sum(independent.values())!=m['correct'] or sum(all(v) for v in independent_pairs.values())!=m['pair_correct']:
                raise ValueError('independent raw integer rescore differs')
            m['side_recall']={frame:{side:dict(n=sum(r['frame']==frame and r['semantic_answer']==side for r in gold),
                correct=sum(r['frame']==frame and r['semantic_answer']==side and pred[g][r['sample_id']]['semantic_answer']==side for r in gold)) for side in ('left','right')} for frame in ('body','screen')}
            for sides in m['side_recall'].values():
                for v in sides.values():v['recall']=v['correct']/v['n'] if v['n'] else None
            m['body_recall']=m['side_recall']['body']
            m['prediction_distribution']={frame:dict(Counter(str(pred[g][r['sample_id']]['semantic_answer']) for r in gold if r['frame']==frame)) for frame in ('body','screen')}
            metrics[split][g]=m;counts[split][g]=dict(correct=m['correct'],pairs=m['pair_correct'],n=len(gold))
        for a,b in [('M_REP','M_ID')]:
            comparisons[split][a+'__'+b]=dict(**transitions(gold,details[a],details[b]),pairs=pair_transition(gold,details[a],details[b]),
                frames={f:transitions([r for r in gold if r['frame']==f],details[a],details[b]) for f in ('body','screen')})
    evaluation_cost={g:dict(records=len(pred[g]),input_tokens=sum(r['raw']['input_tokens'] for r in pred[g].values()),
        visual_tokens=sum(r['raw']['visual_tokens'] for r in pred[g].values()),generated_tokens=sum(r['raw']['generated_tokens'] for r in pred[g].values()),
        component_seconds=sum(r['raw']['elapsed_seconds'] for r in pred[g].values()),generation_seconds=sum(r['raw']['generation_seconds'] for r in pred[g].values()),
        peak_gpu_bytes=max(r['raw']['peak_gpu_bytes'] for r in pred[g].values())) for g in groups}
    result=dict(groups=metrics,comparisons=comparisons,training=training,evaluation_cost=evaluation_cost,evidence_verified=False,scope=protocol['scope'])
    write_json(out/'metrics.json',result)
    write_json(out/'verification.json',dict(status='passed',checks=['complete raw coverage','strict reparse','same input/prompt/tokens',
        'fresh same-seed identical initial LoRA hashes','1280 microsteps/160 updates','same sample-slot order','weight update and final adapter hashes','independent integer counts'],counts=counts))
    write_json(out/'run_index.json',dict(evaluation=runs,training=training,protocol_sha256=sha256(ROOT/'protocol.json'),full_runs_and_weights_in_git=False))
    historical_root=Path('artifacts/identity_ablation_v1')
    previous_inputs=unique(read_jsonl(historical_root/'eval_inputs.jsonl'))
    if previous_inputs!=inputs:raise ValueError('historical evaluation inputs differ')
    previous=json.loads((historical_root/'protocol.json').read_text())
    for key in ('model','model_download','max_pixels','max_new_tokens','seed'):
        if previous[key]!=protocol[key]:raise ValueError('historical evaluation identity differs')
    historical={}
    for group in ('BASE','A','G','I'):
        file=historical_root/'results'/f'predictions_{group}.jsonl'
        rows=read_jsonl(file);by_id=unique(rows)
        if set(by_id)!=set(inputs):raise ValueError('historical raw coverage')
        for sid,row in by_id.items():
            if any(row[k]!=inputs[sid][k] for k in ('image_sha256','prompt_sha256')):raise ValueError('historical raw identity')
            if strict_answer(row['raw']['text'])!=row['semantic_answer']:raise ValueError('historical raw parser')
        historical[group]=dict(raw_path=str(file),raw_sha256=sha256(file),scores={})
        for split in ('calibration','dev_old','dev_new','dev'):
            m,d=score(sets[split],[by_id[r['sample_id']] for r in sets[split]])
            historical[group]['scores'][split]=dict(correct=sum(r['correct'] for r in d),pair_correct=round(m['pair_accuracy']*m['pair_n']),n=m['n'],pair_n=m['pair_n'])
    write_json(out/'historical_reference.json',dict(groups=historical,scope='background only; old training template differs; no new inference',protocol_sha256=sha256(historical_root/'protocol.json')))
    cards=[]
    for row in sets['calibration']+sets['dev']:
        sid=row['sample_id'];item=inputs[sid];outcomes={g:pred[g][sid]['semantic_answer']==row['semantic_answer'] for g in groups}
        change='improve' if outcomes['M_ID'] and not outcomes['M_REP'] else 'harm' if outcomes['M_REP'] and not outcomes['M_ID'] else 'same'
        from PIL import Image
        with Image.open(item['image']) as original:
            thumb=original.convert('RGB');thumb.thumbnail((640,480));buffer=io.BytesIO();thumb.save(buffer,format='JPEG',quality=75)
        mime='image/jpeg';encoded=base64.b64encode(buffer.getvalue()).decode()
        cells=''.join('<td>'+html.escape(g)+': '+html.escape(str(pred[g][sid]['semantic_answer']))+(' ✓' if outcomes[g] else ' ✗')+'<details><summary>raw</summary><pre>'+html.escape(pred[g][sid]['raw']['text'])+'</pre></details></td>' for g in groups)
        cards.append(f'<article data-change="{change}" data-relation="{relation[sid]}" data-split="{item["split"]}"><h3>{html.escape(sid)} · {item["split"]} · {relation[sid]}</h3><p>{html.escape(row["question"])}；标签：{row["semantic_answer"]}</p><img loading="lazy" src="data:{mime};base64,{encoded}"><table><tr>{cells}</tr></table></article>')
    page='''<!doctype html><meta charset="utf-8"><title>身份信息匹配对照</title><style>body{font:16px sans-serif;max-width:1100px;margin:24px auto}img{max-width:420px;max-height:340px}article{border-top:1px solid #ccc;padding:12px}td{vertical-align:top;width:25%;padding:8px}pre{white-space:pre-wrap}button{margin:6px}</style><h1>原图身份信息匹配对照</h1><p>现有语料单种子开发结果；辅助标签，evidence_verified=false。筛选指 M_REP→M_ID 变化。</p><label>参照系关系 <select id="relation" onchange="apply()"><option value="all">全部</option><option value="same">相同</option><option value="opposite">相反</option></select></label><button onclick="filter('all')">全部</button><button onclick="filter('improve')">改善</button><button onclick="filter('harm')">退化</button><button onclick="filter('same')">不变</button>'''+''.join(cards)+'''<script>let change='all';function filter(v){change=v;apply()}function apply(){let r=document.getElementById('relation').value;document.querySelectorAll('article').forEach(e=>e.hidden=(change!=='all'&&e.dataset.change!==change)||(r!=='all'&&e.dataset.relation!==r))}</script>'''
    (out/'review.html').write_text(page)
    lines=['# 原图身份信息匹配对照', '',
        '用途：记录现有数据单种子M_REP/M_ID实验。使用：与metrics.json、verification.json、run_index.json及review.html交叉核对。输入为冻结训练与真实预测，输出为开发结论。', '',
        '两组从同一原始Qwen3.5-4B独立初始化同配置LoRA，仅用320对训练原图；答案slot相同，状态slot的共同auxiliary_side分别监督为body_identity或semantic_answer。所有用户输入、目标结构和token长度匹配；仅辅助值不同。53对备用train作校准，100对dev作方案确定后的开发评价；历史暴露与辅助来源保留，evidence_verified=false。', '',
        '|划分|组|正确/题数|两题均正确/对数|body|screen|身体左召回|身体右召回|', '|---|---|---|---|---|---|---|---|']
    for split in metrics:
        for group,m in metrics[split].items():
            lines.append(f"|{split}|{group}|{m['correct']}/{m['n']}|{m['pair_correct']}/{m['pair_n']}|{m['frames']['body']['accuracy']:.1%}|{m['frames']['screen']['accuracy']:.1%}|{pct(m['body_recall']['left']['recall'])}|{pct(m['body_recall']['right']['recall'])}|")
    lines.extend(['', '|dev组|类别|召回正确/总数|召回率|', '|---|---|---|---|'])
    for group,m in metrics['dev'].items():
        for frame,sides in m['side_recall'].items():
            for side,v in sides.items():
                lines.append(f"|{group}|{frame}/{side}|{v['correct']}/{v['n']}|{v['recall']:.1%}|")
    lines.extend(['', '|划分|组|格式失败|unknown|body预测left/right|screen预测left/right|', '|---|---|---|---|---|---|'])
    for split in ('calibration','dev'):
        for group,m in metrics[split].items():
            d=m['prediction_distribution'];status=m['status_counts']
            lines.append(f"|{split}|{group}|{status.get('format_failure',0)}|{status.get('unknown',0)}|{d['body'].get('left',0)}/{d['body'].get('right',0)}|{d['screen'].get('left',0)}/{d['screen'].get('right',0)}|")
    lines.extend(['', '|dev比较|纠错|致错|单题净变化/95%区间|配对净变化/95%区间|', '|---|---|---|---|---|'])
    for name,c in comparisons['dev'].items():
        lines.append(f"|{name}|{c['wrong_to_right']}|{c['right_to_wrong']}|{c['net_accuracy_change']:.1%} / {c['net_change_ci95']}|{c['pairs']['net_accuracy_change']:.1%} / {c['pairs']['net_change_ci95']}|")
    lines.extend(['', '区间按source_group配对bootstrap 2000次、seed20260920；为探索性开发区间，不能消除历史暴露或单种子限制。unknown/格式失败仍计错。', '',
        '|训练组|单GPU训练壁钟秒|显存峰值GB|监督token|用户前缀token|视觉token|辅助值token|', '|---|---|---|---|---|---|---|'])
    for group,t in training.items():
        lines.append(f"|{group}|{t['seconds']:.1f}|{t['peak_gpu_bytes']/1e9:.2f}|{t['supervised_tokens']}|{t['input_tokens']}|{t['visual_tokens']}|{t['auxiliary_tokens']}|")
    lines.extend(['', '同样本顺序与160次名义optimizer更新；继承原调度最后一步LR=0，159次非零学习率更新。input_tokens指用户前缀，完整处理序列token=前缀+监督；视觉token包含在前缀内。本轮逐例完整模板长度相同、token权重相同，但不据此宣称实际计算耗时相同。训练秒数含CPU输入准备与checkpoint保存，是单GPU训练壁钟时间，并非CUDA kernel事件时间或在线延迟。训练初始化哈希一致且最终权重均变化，旧adapter和smoke权重均未用于正式初始化。', '',
        '解释边界：M_ID−M_REP隔离共同中性辅助字段的身份信息与重复当前答案内容。body题辅助值相同，训练差异仅来自部分screen题。即使阳性也不能单凭本实验声称学会身体结构绑定，阴性也不否定其他身份建模方法。相同/相反子集按冻结标签预定，属于探索性辅助解释。旧I/G训练模板不同，不作跨模板因果归因。没有根据dev修改规则、选checkpoint或追加训练。', '',
        '完整权重、run/source_snapshot与steps保留独立任务NAS，紧凑raw和指标随Git；review.html内嵌原图缩略图，仅供核验，实际模型原图哈希见逐题记录。'])
    lines.extend(['', '|评价组：校准＋dev共306题|生成token|输入token|视觉token|组件总秒|生成组件秒|峰值GB|', '|---|---|---|---|---|---|---|'])
    for group,c in evaluation_cost.items():
        lines.append(f"|{group}|{c['generated_tokens']}|{c['input_tokens']}|{c['visual_tokens']}|{c['component_seconds']:.2f}|{c['generation_seconds']:.2f}|{c['peak_gpu_bytes']/1e9:.2f}|")
    lines.extend(['', '评价时间为逐题组件累计，不含模型初始化，不称在线端到端延迟。训练实际辅助值监督均为640 token；206/640状态任务（32.2%）、206/1280序列（16.1%）不同，序列化目标恰好206个token不同，占68982监督token约0.30%。这些仅描述干预范围，不认定为结果原因，也不据此追加训练或调权。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'artifact_manifest.json',dict(files={str(p):sha256(p) for p in sorted(out.glob('*')) if p.is_file()},
        regeneration='python -m mirrorframe.identity_match_report; original raw and adapters preserved in task NAS runs'))
    print(json.dumps(counts,ensure_ascii=False))

if __name__=='__main__':report()
