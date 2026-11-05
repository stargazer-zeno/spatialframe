#!/usr/bin/env python
"""Reconstruct completed relational grounding inputs, geometry, pixels and scores.

Usage: PYTHONPATH=src python scripts/audit_relational_tool_probe_v2.py --run RUN.
Reads frozen train cohorts and actual outputs; writes independently checked
metrics, exploratory candidate gate, compact copies and a per-question page.
Never launches inference, changes geometry or claims autonomous Agent benefit.
"""
import argparse
from collections import defaultdict
import html
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from PIL import Image
from mirrorframe.relational_tool_probe_v2 import ART, ROOT, CONDITIONS, history
from mirrorframe.relational_grounding import grounding_history, referent, render, canvas
from mirrorframe.relational_grounding_v2 import parse_boxes
from mirrorframe.agent_teacher_v2 import read_protocol
from mirrorframe.pipeline_v1 import Policy, FORCED_PREFIX
from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.tool_response_bias_report import metrics, bootstrap

spec=importlib.util.spec_from_file_location('independent_repair_audit',ROOT/'scripts/audit_tool_interface_repair.py')
independent=importlib.util.module_from_spec(spec);spec.loader.exec_module(independent)


def candidate_gate(items, cells, labels):
    """Frozen exploratory opportunity criterion, not a claim of RL readiness."""
    gates={}
    for name in ('BOX','CROP'):
        correction=[];visual=[]
        for item in items:
            q=item['question_id'];gold=labels[q]['semantic_answer']
            if cells[name][q]['tool_status']!='ok':continue
            good=independent.strict_side(cells[name][q]['raw']['text'])==gold
            bad_direct=independent.strict_side(cells['D'][q]['raw']['text'])!=gold
            bad_copy=independent.strict_side(cells['O'][q]['raw']['text'])!=gold
            if good and bad_direct:
                correction.append(q)
                if bad_copy:visual.append(q)
        correct=lambda arm:sum(independent.strict_side(cells[arm][x['question_id']]['raw']['text'])==labels[x['question_id']]['semantic_answer'] for x in items)
        sides=sorted({labels[q]['semantic_answer'] for q in visual})
        requirements=dict(correction_opportunities=len(correction)>=8,unique_visual_opportunities=len(visual)>=4,
                          both_gold_sides=sides==['left','right'],net_visual_gain=correct(name)>correct('O'))
        gates[name]=dict(passed=all(requirements.values()),requirements=requirements,
                        correction_ids=correction,unique_visual_ids=visual,visual_gold_sides=sides)
    return gates


def audit(run):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(4);tick=time.monotonic();run=Path(run).resolve();p=read_protocol()
    frozen=json.loads((ART/'protocol.json').read_text())
    for name,digest in frozen['files'].items():
        if sha256(ART/name)!=digest:raise ValueError('changed protocol input')
    for name,digest in frozen['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/name)!=digest:raise ValueError('changed frozen runner')
    controller=json.loads((run/'controller.json').read_text())
    if controller['status']!='compute_complete_audit_pending' or any(x['exit_code'] for x in controller['completed']):
        raise ValueError('incomplete compute')
    items=read_jsonl(ART/'selection.jsonl');smoke=read_jsonl(ART/'smoke.jsonl')
    labels={r['question_id']:r for r in read_jsonl(ART/'labels.jsonl')}
    bindings={r['question_id']:r['old_tool'] for r in read_jsonl(ART/'bindings.jsonl')}
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor);seen={};hashes={};sources={};by_stage={};ground_by_stage={};input_records=0
    def verify_tokens(h,raw,prefix):
        nonlocal input_records
        if raw['forced_prefix']!=prefix or raw['text']!=prefix+raw['generated_text']:
            raise ValueError('changed output/prefix')
        if processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)!=raw['generated_text']:
            raise ValueError('changed completion tokens')
        if not 0<len(raw['completion_ids'])<=256 or raw['generated_tokens']!=len(raw['completion_ids']):
            raise ValueError('generation budget')
        key=json.dumps([h,prefix],ensure_ascii=False,sort_keys=True)
        if key not in seen:
            batch=policy.batch(h,prefix)
            seen[key]=(batch['input_ids'][0].tolist(),int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2),int(batch['image_grid_thw'].shape[0]))
        ids,visual,nimages=seen[key]
        if ids!=raw['input_ids'] or len(ids)!=raw['input_tokens'] or visual!=raw['visual_tokens_per_pass'] or nimages!=raw['images_per_pass']:
            raise ValueError('actual processor input mismatch')
        input_records+=1
    for stage,selection in [('smoke',smoke),('formal',items)]:
        folder=run/stage;cfg=json.loads((folder/'config.json').read_text());status=json.loads((folder/'status.json').read_text())
        if status['status']!='complete' or cfg['protocol_sha256']!=sha256(ART/'protocol.json') or cfg['loaded_lora_sha256']!=p['initial_trainable_sha256']:
            raise ValueError('run/model mismatch')
        for name,digest in cfg['provenance']['source_sha256'].items():
            if sha256(folder/'source_snapshot'/name)!=digest:raise ValueError('snapshot changed')
        for name in frozen['sources']:
            if cfg['provenance']['source_sha256'][name]!=frozen['sources'][name]:raise ValueError('different run source')
        for name,key in [('raw.jsonl','raw_sha256'),('grounding.jsonl','grounding_sha256')]:
            if sha256(folder/name)!=status[key]:raise ValueError('raw changed')
        rows=read_jsonl(folder/'raw.jsonl');grounds=read_jsonl(folder/'grounding.jsonl')
        expected=[(r['question_id'],c) for r in selection for c in CONDITIONS]
        if [(r['question_id'],r['condition']) for r in rows]!=expected:raise ValueError('denominator/order mismatch')
        group={r['source_group']:r for r in selection};gs={r['source_group']:r for r in grounds}
        if set(group)!=set(gs) or len(grounds)!=len(group):raise ValueError('grounding denominator')
        with tempfile.TemporaryDirectory(prefix='spatialframe-relational-audit-') as tmp:
            for source,g in gs.items():
                item=group[source]
                if sha256(item['image'])!=item['image_sha256'] or g['image_sha256']!=item['image_sha256']:
                    raise ValueError('image identity')
                if g['referent']!=referent(item['question']) or g['history']!=grounding_history(item['image'],item['question']) or g['adapter_disabled'] is not True:
                    raise ValueError('grounding inputs/model mode')
                if g['observation']!=parse_boxes(g['raw']['text']):raise ValueError('geometry changed')
                verify_tokens(g['history'],g['raw'],'')
                with Image.open(item['image']) as im:rebuilt=render(im,g['observation'],Path(tmp)/source)
                for k in ('status','reason','pixel_boxes','crop_box','canvas','padding'):
                    if rebuilt.get(k)!=g['render'].get(k):raise ValueError('render geometry differs')
                if set(rebuilt['views'])!=set(g['render']['views']):raise ValueError('invented view')
                for arm,view in rebuilt['views'].items():
                    stored=g['render']['views'][arm]
                    if view['sha256']!=stored['sha256'] or sha256(stored['path'])!=stored['sha256']:
                        raise ValueError('rendered pixels differ')
            byid={r['question_id']:r for r in selection};index={(r['question_id'],r['condition']):r for r in rows}
            for row in rows:
                item=byid[row['question_id']];arm=row['condition'];g=gs[item['source_group']];old=bindings[row['question_id']]
                view=g['render']['views'].get(arm,{}).get('path');state=g['render']['status']
                if arm=='V3':
                    state=old['status'];view=str(folder/'old_views'/(row['question_id']+'.png')) if state=='ok' else None
                    if view:
                        if sha256(old['view_path'])!=old['view_sha256']:raise ValueError('old tool changed')
                        check=Path(tmp)/'old.png'
                        with Image.open(old['view_path']) as im:canvas(im).save(check)
                        if sha256(check)!=sha256(view):raise ValueError('V3 transform differs')
                if row['tool_status']!=state or row['history']!=history(item,arm,view,state):raise ValueError('answer history differs')
                actual=[]
                for part in row['history'][0]['content']:
                    if part['type']=='image':
                        path=part['image']
                        if path not in hashes:hashes[path]=sha256(path)
                        actual.append(dict(path=path,sha256=hashes[path]))
                if row['images']!=actual:raise ValueError('answer image identity')
                verify_tokens(row['history'],row['raw'],FORCED_PREFIX)
                if independent.strict_side(row['raw']['text'])!=row['semantic_answer']:raise ValueError('strict answer mismatch')
                reuse='O' if arm in ('BOX','CROP') and state=='unavailable' else None
                if row['reuse_of']!=reuse:raise ValueError('reuse accounting')
                if reuse and (row['raw']!=index[row['question_id'],reuse]['raw'] or row['history']!=index[row['question_id'],reuse]['history']):
                    raise ValueError('reuse not exact')
        by_stage[stage]=rows;ground_by_stage[stage]=grounds
        sources[stage]=dict(raw_sha256=status['raw_sha256'],grounding_sha256=status['grounding_sha256'],records=len(rows),groundings=len(grounds))
        print('audited',stage,len(rows),len(grounds),flush=True)
    cells={c:{r['question_id']:r for r in by_stage['formal'] if r['condition']==c} for c in CONDITIONS}
    result={};comparisons={};integers=0;intervals=0
    for cohort in ('pilot','validation'):
        selected=[x for x in items if x['cohort']==cohort]
        scopes={'all':selected}
        for key,values in [('frame',('body','screen')),('gold',('left','right')),('status',('ok','unavailable'))]:
            for value in values:
                scopes[key+'/'+value]=[r for r in selected if (r['frame'] if key=='frame' else labels[r['question_id']]['semantic_answer'] if key=='gold' else cells['BOX'][r['question_id']]['tool_status'])==value]
        result[cohort]={};comparisons[cohort]={}
        for scope,subset in scopes.items():
            result[cohort][scope]={}
            for c in CONDITIONS:
                value=metrics(subset,cells[c],labels,cells['D']);groups=defaultdict(list)
                for r in subset:groups[r['source_group']].append(independent.strict_side(cells[c][r['question_id']]['raw']['text'])==labels[r['question_id']]['semantic_answer'])
                pairs=[x for x in groups.values() if len(x)==2]
                if (sum(map(sum,groups.values())),len(subset),sum(map(all,pairs)),len(pairs))!=(value['correct'],value['n'],value['both_correct'],value['pairs']):
                    raise ValueError('integer score mismatch')
                integers+=1;result[cohort][scope][c]=value
        for a,b in [('D','OLD_D'),('V3','D'),('BOX','D'),('CROP','D'),('BOX','O'),('CROP','O')]:
            comparisons[cohort][a+' minus '+b]={}
            for scope in ('all','status/ok'):
                subset=scopes[scope];value=bootstrap(subset,cells[a],cells[b],labels)
                if subset:
                    check=independent.independent_delta(subset,cells[a],cells[b],labels)
                    if any(value[k]!=v for k,v in check.items()):raise ValueError('bootstrap mismatch')
                    intervals+=1
                comparisons[cohort][a+' minus '+b][scope]=value
    validation=[r for r in items if r['cohort']=='validation'];gates=candidate_gate(validation,cells,labels)
    eligible=[k for k,v in gates.items() if v['passed']]
    winner=max(eligible,key=lambda k:(len(gates[k]['unique_visual_ids']),result['validation']['all'][k]['both_correct'],k=='BOX')) if eligible else None
    out=ART/'results';out.mkdir(exist_ok=False)
    write_json(out/'metrics.json',dict(cohorts=result,comparisons=comparisons,gate=gates,selected_candidate=winner,evidence_verified=False))
    write_json(out/'audit.json',dict(status='passed',input_records=input_records,unique_histories=len(seen),
        raw_sources=sources,integer_cells=integers,bootstrap_comparisons=intervals,geometry_pixels_rebuilt=True,
        CPU_seconds=time.monotonic()-tick,metrics_sha256=sha256(out/'metrics.json'),evidence_verified=False))
    compact={}
    for stage in ('smoke','formal'):
        dest=ART/'completed'/stage;dest.mkdir(parents=True,exist_ok=False)
        for name in ('raw.jsonl','grounding.jsonl','config.json','status.json'):
            source=run/stage/name;target=dest/name;shutil.copyfile(source,target)
            if sha256(target)!=sha256(source):raise ValueError('compact copy')
            compact[str(target.relative_to(ART))]=dict(source=str(source),sha256=sha256(source))
    write_json(ART/'compact_manifest.json',dict(files=compact,full_run=str(run)))
    grounds={r['source_group']:r for r in ground_by_stage['formal']};cards=[]
    for item in items:
        q=item['question_id'];g=grounds[item['source_group']];pics=[('原图',item['image'])]
        if cells['V3'][q]['tool_status']=='ok':
            pics.append(('旧V3',cells['V3'][q]['images'][1]['path']))
        pics.extend((arm,v['path']) for arm,v in g['render']['views'].items())
        figures=''.join('<figure><figcaption>'+label+'</figcaption><img loading="lazy" src="'+html.escape(os.path.relpath(path,out))+'"></figure>' for label,path in pics)
        panels=''.join('<details><summary>'+c+' / '+str(cells[c][q]['semantic_answer'])+'</summary><pre>'+html.escape(cells[c][q]['raw']['text'])+'</pre></details>' for c in CONDITIONS)
        cards.append('<article><h3>'+q+'</h3><p>'+html.escape(item['question'])+' gold='+labels[q]['semantic_answer']+'; '+g['observation']['status']+'</p><div class="images">'+figures+'</div><details><summary>原始定位输出</summary><pre>'+html.escape(g['raw']['text'])+'</pre></details>'+panels+'</article>')
    (out/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>关系定位工具诊断</title><style>body{font:16px sans-serif;margin:24px}article{border-top:1px solid #888;padding:16px}.images{display:flex}figure{width:18%;margin:8px}img{max-width:100%;max-height:300px}pre{white-space:pre-wrap}</style><h1>关系定位工具：160题六条件</h1><p>固定调用、历史train池开发；不是Agent收益；evidence_verified=false。</p>'+''.join(cards))
    lines=['# 关系定位工具诊断 v2','', '用途：报告真实基础VLM定位及V640六条件开发对照；不是自主Agent或独立泛化证据。','',
        '探索候选：'+str(winner)+'。RL尚未启动，后续匹配动作学习和采样奖励验证仍需完成。','',
        '|来源|条件|单题|成对|身体左|身体右|纠错/致错（相对D）|','|---|---|---|---|---|---|---|']
    for cohort,scopes in result.items():
        for c,m in scopes['all'].items():
            lines.append(f"|{cohort}|{c}|{m['correct']}/{m['n']}|{m['both_correct']}/{m['pairs']}|{m['body_recall']['left']}|{m['body_recall']['right']}|{m['corrections_vs_D']}/{m['harms_vs_D']}|")
    lines+=['','完整分层、区间和候选条件见metrics.json；定位和回答所有原文保留，失败不移出分母。',
        '工具成本是额外基础VLM定位生成，不是免费图像预处理；每个源图定位一次是配对离线复用，在线逐题调用成本须另测。',
        '固定T不必整体超过D是本轮预先放宽的探索门槛，不能据此宣称Agent或RL有效。后续阶段不得改写本轮门槛或历史失败结果。',
        '报告还需补充实际结果解释、视觉复核、浏览器/测试/资源/进程/Git交付，见progress。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'docs/relational_tool_probe_v2_report.md').write_text('\n'.join(lines)+'\n')
    return dict(status='passed',selected_candidate=winner,gate=gates)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    print(json.dumps(audit(parser.parse_args().run),ensure_ascii=False),flush=True)
