#!/usr/bin/env python
"""Audit and report completed tool-interface repair without new model inference.

Usage: PYTHONPATH=src python scripts/audit_tool_interface_repair.py --run RUN.
Checks frozen histories/images/processor tokens and independent strict scores,
then writes cohort metrics, bootstrap, candidate gate, review page and compact
source bindings. Does not train, tune prompts, repair answers or launch RL.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import random
import shutil
import time
from mirrorframe.tool_interface_repair import ART, ROOT, CONDITIONS, history
from mirrorframe.agent_teacher_v2 import read_protocol
from mirrorframe.pipeline_v1 import Policy, FORCED_PREFIX
from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.tool_response_bias_report import metrics, bootstrap


def strict_side(text):
    def unique(pairs):
        if len(pairs)!=len(dict(pairs)):raise ValueError('duplicate key')
        return dict(pairs)
    try:
        obj=json.loads(text,object_pairs_hook=unique)
        if isinstance(obj,dict) and set(obj)=={'action','semantic_answer'} and obj['action']=='answer' and obj['semantic_answer'] in ('left','right','unknown'):
            return obj['semantic_answer']
    except (ValueError,TypeError):pass
    return None


def independent_delta(items,a,b,labels):
    groups=defaultdict(list)
    for item in items:groups[item['source_group']].append(item['question_id'])
    values=[]
    for ids in groups.values():
        first=[strict_side(a[q]['raw']['text'])==labels[q]['semantic_answer'] for q in ids]
        second=[strict_side(b[q]['raw']['text'])==labels[q]['semantic_answer'] for q in ids]
        values.append((sum(first)-sum(second),len(ids),int(all(first))-int(all(second)),len(ids)==2))
    rng=random.Random(20260920);singles=[];pairs=[]
    for _ in range(2000):
        sample=[values[rng.randrange(len(values))] for _ in values]
        singles.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
        complete=[x for x in sample if x[3]]
        if complete:pairs.append(sum(x[2] for x in complete)/len(complete))
    singles.sort();pairs.sort()
    return dict(accuracy_delta=sum(x[0] for x in values)/sum(x[1] for x in values),accuracy_ci95=[singles[49],singles[1949]],
                pair_delta=sum(x[2] for x in values if x[3])/sum(x[3] for x in values),pair_ci95=[pairs[49],pairs[1949]])


def audit(run):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(4);tick=time.monotonic();run=Path(run).resolve();f=json.loads((ART/'protocol.json').read_text());p=read_protocol()
    for name,digest in f['files'].items():
        if sha256(ART/name)!=digest:raise ValueError('frozen source changed')
    controller=json.loads((run/'controller.json').read_text())
    if controller['status']!='compute_complete_audit_pending' or any(s['exit_code'] for s in controller['completed']):raise ValueError('compute not complete')
    items=read_jsonl(ART/'selection.jsonl');smoke=read_jsonl(ART/'smoke.jsonl');labels={r['question_id']:r for r in read_jsonl(ART/'labels.jsonl')}
    bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')}
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor);seen={};image_hashes={};raw_by_stage={};source_checks={};total=0;unique_generations=0
    for stage,selected in [('smoke',smoke),('formal',items)]:
        path=run/stage;status=json.loads((path/'status.json').read_text());cfg=json.loads((path/'config.json').read_text());rows=read_jsonl(path/'raw.jsonl')
        if status['status']!='complete' or status['raw_sha256']!=sha256(path/'raw.jsonl'):raise ValueError('raw not complete/changed')
        if cfg['adapter']!=f['adapter'] or cfg['loaded_lora_sha256']!=p['initial_trainable_sha256'] or cfg['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('model/protocol identity')
        if cfg['provenance']['source_sha256']['tool_interface_repair.py']!=f['source_sha256']:raise ValueError('frozen code identity')
        for name,digest in cfg['provenance']['source_sha256'].items():
            if sha256(path/'source_snapshot'/name)!=digest:raise ValueError('snapshot changed')
        expected=[(x['question_id'],c) for x in selected for c in CONDITIONS]
        if [(r['question_id'],r['condition']) for r in rows]!=expected or len(rows)!=cfg['expected_records']:raise ValueError('denominator/order')
        byid={r['question_id']:r for r in selected};index={(r['question_id'],r['condition']):r for r in rows}
        for row in rows:
            item=byid[row['question_id']];b=bindings[row['question_id']];raw=row['raw'];condition=row['condition']
            prefix='' if condition=='OLD_T' else FORCED_PREFIX
            if row['history']!=history(item,b['tool'],condition,b['control']['path'] if b['control'] else None):raise ValueError('history differs from public input')
            if row['tool']!=b['tool'] or row['question_version']!=item['question_version']:raise ValueError('tool/question identity')
            if raw['forced_prefix']!=prefix or raw['text']!=prefix+raw['generated_text']:raise ValueError('modified prefix/output')
            if processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)!=raw['generated_text']:raise ValueError('completion text modified')
            if strict_side(raw['text'])!=row['semantic_answer']:raise ValueError('parsed prediction changed')
            if raw['generated_tokens']!=len(raw['completion_ids']) or raw['generated_tokens']>256:raise ValueError('budget')
            actual_images=[]
            for turn in row['history']:
                if isinstance(turn['content'],list):
                    for part in turn['content']:
                        if part['type']=='image':
                            path_image=part['image']
                            if path_image not in image_hashes:image_hashes[path_image]=sha256(path_image)
                            actual_images.append(dict(path=path_image,sha256=image_hashes[path_image]))
            if row['images']!=actual_images:raise ValueError('actual image identity')
            if actual_images[0]['sha256']!=item['image_sha256']:raise ValueError('original image changed')
            if b['tool']['status']=='ok' and condition.endswith('_T') and actual_images[-1]['sha256']!=b['tool']['view_sha256']:raise ValueError('V3 image changed')
            if b['control'] and condition.endswith('_O') and actual_images[-1]['sha256']!=b['control']['sha256']:raise ValueError('control image changed')
            key=json.dumps([row['history'],prefix],sort_keys=True,ensure_ascii=False)
            if key not in seen:
                batch=policy.batch(row['history'],prefix)
                seen[key]=(batch['input_ids'][0].tolist(),int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2),int(batch['image_grid_thw'].shape[0]))
            ids,visual,nimages=seen[key]
            if ids!=raw['input_ids'] or len(ids)!=raw['input_tokens'] or visual!=raw['visual_tokens_per_pass'] or nimages!=raw['images_per_pass']:raise ValueError('processor identity')
            expected_reuse=condition[:-1]+'T' if condition.endswith('_O') and b['tool']['status']=='unavailable' else None
            if row['reuse_of']!=expected_reuse:raise ValueError('wrong reuse')
            if expected_reuse:
                target=index[row['question_id'],expected_reuse]
                if row['history']!=target['history'] or raw!=target['raw']:raise ValueError('reuse not identical')
            else:unique_generations+=1
            total+=1
        raw_by_stage[stage]=rows;source_checks[stage]=dict(path=str(path),raw_sha256=sha256(path/'raw.jsonl'),records=len(rows))
        print('input audit',stage,len(rows),flush=True)
    cells={c:{r['question_id']:r for r in raw_by_stage['formal'] if r['condition']==c} for c in CONDITIONS}
    result={};comparisons={};integer_cells=0;comparison_checks=0
    for cohort in ('pilot','validation'):
        selected=[r for r in items if r['cohort']==cohort];scopes={'all':selected}
        for name,values in [('frame',('body','screen')),('gold',('left','right')),('status',('ok','unavailable'))]:
            for value in values:scopes[name+'/'+value]=[r for r in selected if (r['frame'] if name=='frame' else labels[r['question_id']]['semantic_answer'] if name=='gold' else bindings[r['question_id']]['tool']['status'])==value]
        result[cohort]={};comparisons[cohort]={}
        for scope,subset in scopes.items():
            result[cohort][scope]={}
            for c in CONDITIONS:
                m=metrics(subset,cells[c],labels,cells['OLD_D']);result[cohort][scope][c]=m
                independent={r['question_id']:strict_side(cells[c][r['question_id']]['raw']['text'])==labels[r['question_id']]['semantic_answer'] for r in subset};groups=defaultdict(list)
                for r in subset:groups[r['source_group']].append(independent[r['question_id']])
                full=[v for v in groups.values() if len(v)==2]
                if (sum(independent.values()),len(independent),sum(all(v) for v in full),len(full))!=(m['correct'],m['n'],m['both_correct'],m['pairs']):raise ValueError('independent integer scores')
                integer_cells+=1
        for a,b in f['comparisons']:
            comparisons[cohort][a+' minus '+b]={}
            for scope in ('all','status/ok'):
                subset=scopes[scope];value=bootstrap(subset,cells[a],cells[b],labels);independent=independent_delta(subset,cells[a],cells[b],labels)
                if any(value[k]!=v for k,v in independent.items()):raise ValueError('independent bootstrap differs')
                comparisons[cohort][a+' minus '+b][scope]=value;comparison_checks+=1
    gate={};v=result['validation']['all'];ok=result['validation']['status/ok']
    for family in ('CLEAN','GROUND'):
        t=v[family+'_T'];d=v[family+'_D'];old=v['OLD_D']
        requirements=dict(pair_vs_own=t['both_correct']>d['both_correct'],pair_vs_old=t['both_correct']>old['both_correct'],
            single_vs_own=t['correct']>d['correct'],single_vs_old=t['correct']>old['correct'],
            real_visual_signal=ok[family+'_T']['correct']>ok[family+'_O']['correct'],
            preserve_left=t['body_recall']['left']['correct']>=d['body_recall']['left']['correct'],
            preserve_right=t['body_recall']['right']['correct']>=d['body_recall']['right']['correct'])
        gate[family]=dict(requirements=requirements,passed=all(requirements.values()))
    eligible=[family for family in gate if gate[family]['passed']]
    winner=max(eligible,key=lambda fam:(v[fam+'_T']['both_correct']-v[fam+'_D']['both_correct'],v[fam+'_T']['correct']-v[fam+'_D']['correct'],fam=='CLEAN')) if eligible else None
    # Exposed pilot reproducibility is reported; the old records are never reused.
    oldraw=read_jsonl(OLD_RAW);oldindex={(r['question_id'],r['condition']):r for r in oldraw};reproduction={}
    for current,previous in [('OLD_D','D'),('OLD_T','T-old')]:
        subset=[r for r in items if r['cohort']=='pilot']
        reproduction[current]=dict(n=len(subset),input_mismatches=sum(cells[current][r['question_id']]['raw']['input_ids']!=oldindex[r['question_id'],previous]['raw']['input_ids'] for r in subset),
            output_changes=sum(cells[current][r['question_id']]['raw']['text']!=oldindex[r['question_id'],previous]['raw']['text'] for r in subset))
    out=ART/'results';out.mkdir(exist_ok=False)
    write_json(out/'metrics.json',dict(cohorts=result,comparisons=comparisons,gate=gate,selected_candidate=winner,reproduction=reproduction,evidence_verified=False))
    write_json(out/'audit.json',dict(status='passed',integer_cells=integer_cells,bootstrap_comparisons=comparison_checks,raw_sources=source_checks,
        input_records=total,unique_histories=len(seen),unique_actual_generations=unique_generations,unique_images=len(image_hashes),
        input_ids_reconstructed=True,completion_text_unmodified=True,CPU_seconds=time.monotonic()-tick,metrics_sha256=sha256(out/'metrics.json'),evidence_verified=False))
    compact={}
    for stage in ('smoke','formal'):
        dest=ART/'completed'/stage;dest.mkdir(parents=True,exist_ok=False)
        for name in ('raw.jsonl','config.json','status.json'):
            source=run/stage/name;target=dest/name;shutil.copyfile(source,target)
            if sha256(source)!=sha256(target):raise ValueError('compact copy')
            compact[str(target.relative_to(ART))]=dict(source=str(source),sha256=sha256(source))
    write_json(ART/'compact_manifest.json',dict(files=compact,full_run=str(run)))
    cards=[]
    for item in items:
        q=item['question_id'];b=bindings[q];pics=[('原图',item['image'])]
        if b['tool']['status']=='ok':pics += [('实际V3',b['tool']['view_path']),('无标记副本（消融）',b['control']['path'])]
        images=''.join('<figure><figcaption>'+label+'</figcaption><img loading="lazy" src="'+html.escape(os.path.relpath(path,out))+'"></figure>' for label,path in pics)
        bits={c:strict_side(cells[c][q]['raw']['text'])==labels[q]['semantic_answer'] for c in CONDITIONS}
        attrs=' '.join('data-'+fam.lower()+'="'+('improve' if bits[fam+'_T'] and not bits[fam+'_D'] else 'harm' if bits[fam+'_D'] and not bits[fam+'_T'] else 'same')+'"' for fam in ('CLEAN','GROUND'))
        panels=''.join('<details><summary>'+c+'：'+html.escape(str(strict_side(cells[c][q]['raw']['text'])))+'</summary><pre>'+html.escape(cells[c][q]['raw']['text'])+'</pre></details>' for c in CONDITIONS)
        cards.append('<article '+attrs+' data-cohort="'+item['cohort']+'"><h3>'+q+'</h3><p>'+html.escape(item['question'])+' gold='+labels[q]['semantic_answer']+' tool='+b['tool']['status']+'</p><div class="images">'+images+'</div>'+panels+'</article>')
    (out/'review.html').write_text('''<!doctype html><meta charset="utf-8"><title>工具接口修复候选</title><style>body{font:16px sans-serif;margin:24px}article{border-top:1px solid #aaa;padding:16px}.images{display:flex}figure{width:31%;margin:8px}img{max-width:100%;max-height:340px}pre{white-space:pre-wrap}</style><h1>256题八条件检查</h1><p>固定工具候选，不是Agent自主收益；训练集开发，evidence_verified=false。</p><select id="family"><option value="clean">CLEAN</option><option value="ground">GROUND</option></select><select id="change"><option value="all">全部</option><option value="improve">T对D改善</option><option value="harm">T对D退化</option><option value="same">不变</option></select><select id="cohort"><option value="all">全部</option><option>pilot</option><option>validation</option></select>'''+''.join(cards)+'''<script>function filter(){let f=document.getElementById('family').value,c=document.getElementById('change').value,s=document.getElementById('cohort').value;document.querySelectorAll('article').forEach(x=>x.hidden=(c!=='all'&&x.dataset[f]!==c)||(s!=='all'&&x.dataset.cohort!==s))}document.querySelectorAll('select').forEach(x=>x.onchange=filter)</script>''')
    lines=['# 工具接口修复候选 v1 结果','', '用途：报告固定两候选的train开发对照。读取完整指标、审计和逐题页；不代表独立泛化或Agent自主收益。','',
        '候选前进门槛：'+('通过，候选为'+winner if winner else '两候选均未通过，不扩建教师/SFT，不进入RL。'),'',
        '|来源|条件|单题|两题均对|身体左召回|身体右召回|对OLD_D纠错/致错|','|---|---|---|---|---|---|---|']
    for cohort in result:
        for c,m in result[cohort]['all'].items():lines.append(f"|{cohort}|{c}|{m['correct']}/{m['n']}|{m['both_correct']}/{m['pairs']}|{m['body_recall']['left']['correct']}/{m['body_recall']['left']['n']}|{m['body_recall']['right']['correct']}/{m['body_recall']['right']['n']}|{m['corrections_vs_D']}/{m['harms_vs_D']}|")
    lines+=['','|来源|比较|单题差|配对差|配对95%区间|','|---|---|---|---|---|']
    for cohort,comp in comparisons.items():
        for name,scopes in comp.items():
            c=scopes['all'];lines.append(f"|{cohort}|{name}|{c['accuracy_delta']:.4f}|{c['pair_delta']:.4f}|{c['pair_ci95']}|")
    lines+=['','完整可用性/题型/左右分层、成本和ok-only视觉对照见metrics.json；所有失败/unknown保留分母。',
            '前轮pilot输入与本次重算对比：'+str(reproduction),'',
            '新验证集与前轮pilot/smoke源图隔离，但来自历史教师使用过的train池。仅固定两种候选，没有追加提示搜索。接口改变以整段模板+生成前缀为单位，不能归因于单个词。',
            '18例助手审查不是独立人工真值，不修改历史gold/几何。旧14个左纠错中13个在无标记副本旧提示也正确，5例工具不可用；多个目标/人物框可见错配。',
            f'输入/原文核验覆盖smoke+formal共{total}条，独有历史{len(seen)}，独立整数单元{integer_cells}、区间{comparison_checks}项。',
            '浏览器、最终测试、进程收尾和Git交付另附；不把外部固定工具成绩写成自主Agent成绩。']
    (out/'report.md').write_text('\n'.join(lines)+'\n');(ROOT/'docs/tool_interface_repair_v1_report.md').write_text('\n'.join(lines)+'\n')
    return dict(status='passed',selected_candidate=winner,gate=gate,validation=result['validation']['all'])

OLD_RAW=ROOT/'artifacts/tool_response_bias_v1/completed/formal/raw.jsonl'

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    print(json.dumps(audit(parser.parse_args().run),ensure_ascii=False),flush=True)
