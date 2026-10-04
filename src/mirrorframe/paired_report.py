"""Recompute diagnostic metrics and generate a read-only Chinese review package.

Usage: python -m mirrorframe.paired_report --runs A_DIR B_DIR C_DIR D_DIR
--out NEW_DIR. Reads accepted dev gold and independent raw run records; writes
compact predictions, clustered metrics, Chinese Markdown and image-linked HTML.
Never edits annotation records or repairs model output using gold.
"""
import argparse
import html
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from .evaluate import bootstrap
from .io import read_jsonl, write_json, write_jsonl, sha256, safe_image
from .paired_diagnostic import DATA, IMAGES, CONFIG, model_input, parse, select


def unique(rows):
    result = {}
    for row in rows:
        sid = row['sample_id']
        if sid in result:
            raise ValueError('duplicate prediction ID: ' + sid)
        result[sid] = row
    return result


def outcome(prediction):
    if prediction is None:
        return None, 'missing'
    if str(prediction.get('reason', '')).startswith('inference_failure:'):
        return None, 'inference_failure'
    # Score raw text again instead of trusting a cached semantic answer.
    answer, reason = parse(prediction.get('raw', {}).get('text', ''))
    if reason:
        return None, 'format_failure'
    return answer, 'unknown' if answer == 'unknown' else 'answered'


def score(gold, predictions):
    truth, pred = unique(gold), unique(predictions)
    if set(pred) - set(truth):
        raise ValueError('unexpected prediction IDs')
    pairs, groups, frames = defaultdict(list), defaultdict(list), defaultdict(list)
    statuses = defaultdict(int)
    details = []
    for sid, row in truth.items():
        answer, status = outcome(pred.get(sid))
        correct = int(answer == row['semantic_answer'])
        statuses[status] += 1
        groups[row['source_group']].append(correct)
        frames[row['frame']].append((row['source_group'], correct))
        pairs[row['pair_id']].append((row['frame'], row['source_group'], correct))
        details.append(dict(sample_id=sid, pair_id=row['pair_id'], answer=answer,
                            status=status, correct=correct))
    pair_groups = defaultdict(list)
    for members in pairs.values():
        if len(members) != 2 or {m[0] for m in members} != {'body', 'screen'} or len({m[1] for m in members}) != 1:
            raise ValueError('invalid body/screen pair')
        pair_groups[members[0][1]].append(int(all(m[2] for m in members)))
    n = len(gold)
    if not n:
        raise ValueError('empty gold')
    metrics = dict(n=n, accuracy=sum(d['correct'] for d in details)/n,
                   accuracy_ci95=bootstrap(groups), pair_n=len(pairs),
                   pair_accuracy=sum(sum(v) for v in pair_groups.values())/len(pairs),
                   pair_ci95=bootstrap(pair_groups), status_counts=dict(statuses),
                   coverage=statuses['answered']/n, bootstrap_unit='source_group',
                   bootstrap_iterations=2000, bootstrap_seed=20260920)
    metrics['frames'] = {}
    for frame, values in frames.items():
        clustered = defaultdict(list)
        for group, value in values:
            clustered[group].append(value)
        metrics['frames'][frame] = dict(n=len(values), accuracy=sum(v for _,v in values)/len(values),
                                       ci95=bootstrap(clustered))
    metrics['cost'] = {}
    for key in ('input_tokens', 'visual_tokens', 'generated_tokens', 'elapsed_seconds',
                'generation_seconds', 'peak_gpu_bytes'):
        values = [p.get('raw', {}).get(key) for p in predictions]
        values = sorted(v for v in values if isinstance(v, (int, float)))
        metrics['cost'][key] = dict(observed_n=len(values), total=sum(values),
                                   median=statistics.median(values) if values else None,
                                   p95=values[min(len(values)-1, int(.95*len(values)))] if values else None,
                                   maximum=max(values) if values else None)
    return metrics, details


def transitions(gold, before, after):
    a, b = unique(before), unique(after)
    changes, grouped = defaultdict(int), defaultdict(list)
    cases = []
    for row in gold:
        sid = row['sample_id']
        x, y = bool(a[sid]['correct']), bool(b[sid]['correct'])
        changes[f'{int(x)}_to_{int(y)}'] += 1
        grouped[row['source_group']].append(int(y)-int(x))
        if x != y:
            cases.append(dict(sample_id=sid, change='correction' if y else 'harm'))
    return dict(wrong_to_right=changes['0_to_1'], right_to_wrong=changes['1_to_0'],
                both_wrong=changes['0_to_0'], both_right=changes['1_to_1'],
                net_accuracy_change=(changes['0_to_1']-changes['1_to_0'])/len(gold),
                net_change_ci95=bootstrap(grouped), cases=cases)


def load_runs(paths, gold):
    if len(paths) != 4:
        raise ValueError('exactly four runs required')
    records, configs = {}, {}
    expected_ids = {r['sample_id'] for r in gold}
    for group, path in zip('ABCD', paths):
        path = Path(path)
        config = json.loads((path/'config.json').read_text())
        if config['group'] != group or config['split'] != 'dev':
            raise ValueError('expected ordered A/B/C/D dev runs')
        if any(config.get(k) != v for k,v in CONFIG.items()):
            raise ValueError('run differs from frozen protocol')
        if config['data_sha256'] != sha256(DATA):
            raise ValueError('data changed since run')
        rows = read_jsonl(path/'predictions.jsonl')
        if set(unique(rows)) != expected_ids:
            raise ValueError('delivery requires all 64 prediction/failure records')
        if json.loads((path/'status.json').read_text()) != {'status':'complete', 'records':64}:
            raise ValueError('run has not completed')
        for row in gold:
            p = unique(rows)[row['sample_id']]
            if p['model_input'] != model_input(row, group):
                raise ValueError('recorded input differs from allowed observation')
        records[group], configs[group] = rows, config
    for field in ('instruction', 'model_download', 'model', 'protocol_sha256', 'prompt_sha256', 'image_sha256'):
        if any(configs[g].get(field) != configs['A'].get(field) for g in 'BCD'):
            raise ValueError('model/prompt mismatch between groups')
    for field in ('model_metadata_sha256', 'weight_files', 'source_sha256', 'packages'):
        if any(configs[g]['provenance'][field] != configs['A']['provenance'][field] for g in 'BCD'):
            raise ValueError('snapshot/dependency mismatch')
    return records, configs


def build(paths, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    gold = select(read_jsonl(DATA), 'dev')
    records, configs = load_runs(paths, gold)
    metrics, details = {}, {}
    for group in 'ABCD':
        metrics[group], details[group] = score(gold, records[group])
        write_jsonl(output/f'predictions_{group}.jsonl', records[group])
    comparisons = {a+'_'+b: transitions(gold, details[a], details[b]) for a,b in ('AB','BC','CD','AD')}
    for a,b in ('AB','BC','CD','AD'):
        comparisons[a+'_'+b]['frames'] = {frame: transitions([r for r in gold if r['frame']==frame], details[a], details[b]) for frame in ('body','screen')}
    write_json(output/'metrics.json', dict(groups=metrics, comparisons=comparisons, evidence_verified=False))
    write_json(output/'run_index.json', dict(runs={g:dict(path=str(p), config=configs[g],
               predictions_sha256=sha256(Path(p)/'predictions.jsonl')) for g,p in zip('ABCD',paths)},
               data_sha256=sha256(DATA), full_runs_synced_to_git=False))
    predictions = {g:unique(records[g]) for g in 'ABCD'}
    scores = {g:unique(details[g]) for g in 'ABCD'}
    analysis = []
    for row in gold:
        states = {g:scores[g][row['sample_id']] for g in 'ABCD'}
        if any(not s['correct'] for s in states.values()):
            analysis.append(dict(sample_id=row['sample_id'], frame=row['frame'],
                attribution='未确定', localization='未确定', subject_ownership='未确定',
                identity='未确定', reference_frame='未确定',
                format={g:s['status']=='format_failure' for g,s in states.items()},
                rationale='框点干预与结果变化只能定位候选瓶颈，不能证明单一错误原因。', outcomes=states))
    write_json(output/'error_analysis.json', dict(cases=analysis, evidence_verified=False))
    report = ['# 32对开发集配对基线与感知诊断', '',
              '用途：报告冻结协议的真实开发诊断；使用：与metrics.json、run_index.json及review.html交叉核验。输入为已接收辅助审核派对与四组原始推理，输出指标与只读核验包。', '',
              '本结果使用机器辅助单人人工审核标签，evidence_verified=false；现有数据有历史暴露，source_group不等于已证明的新来源独立性。不支持独立final或定位工具收益主张。', '',
              '|组|单题正确率|95%区间|body|screen|两题均正确率|配对95%区间|覆盖率|',
              '|---|---|---|---|---|---|---|---|']
    for g,m in metrics.items():
        report.append(f"|{g}|{m['accuracy']:.1%}|{m['accuracy_ci95']}|{m['frames']['body']['accuracy']:.1%}|{m['frames']['screen']['accuracy']:.1%}|{m['pair_accuracy']:.1%}|{m['pair_ci95']}|{m['coverage']:.1%}|")
    report.extend(['', '置信区间按source_group聚类bootstrap 2000次，seed=20260920；unknown、非法格式、缺失和推理失败计错。四组同一原图，附加观察为原图像素数值框点；D点按(x,y)排序，不提供身体侧别名称。', '',
                   '|比较|纠错|致错|净变化|净变化95%区间|', '|---|---|---|---|---|'])
    for key,m in comparisons.items():
        report.append(f"|{key}|{m['wrong_to_right']}|{m['right_to_wrong']}|{m['net_accuracy_change']:+.1%}|{m['net_change_ci95']}|")
    report.extend(['', '格式、拒答/覆盖率、token、耗时与显存明细见metrics.json；成本只汇总有记录的条目，observed_n显示缺失情况。', '',
                   '错误分析：格式错误由原始JSON直接判定；定位、主体归属、身份与参考系因果归因证据不足时均记未确定。纠错/致错案例是优先核验对象，不能从单一干预改善直接证明其错误原因。', '',
                   '人工核验入口：[只读页面](review.html)，可筛选错误、改善及退化。下一阶段应根据核验案例决定真实定位器固定对照；当前不扩标、不训练、不运行GRPO或独立final。'])
    report.extend(['', '## 状态与资源成本', '', '|组|格式失败|unknown|推理失败|输出token总数|耗时合计/秒|延迟p95/秒|峰值显存/GiB|', '|---|---|---|---|---|---|---|---|'])
    for g,m in metrics.items():
        s,c = m['status_counts'],m['cost']
        report.append(f"|{g}|{s.get('format_failure',0)}|{s.get('unknown',0)}|{s.get('inference_failure',0)}|{c['generated_tokens']['total']}|{c['elapsed_seconds']['total']:.2f}|{c['elapsed_seconds']['p95']}|{(c['peak_gpu_bytes']['maximum'] or 0)/2**30:.2f}|")
    report.extend(['', '## 优先核验案例', '', '下列为A→D变化案例；页面还可筛选中间组的改善与退化。病例选择只用于开发诊断，不构成独立错误真值。', ''])
    for case in comparisons['A_D']['cases']:
        sid=case['sample_id']
        report.append(f"- [{sid}](review.html#{sid})：{'改善' if case['change']=='correction' else '退化'}。")
    (output/'report_zh.md').write_text('\n'.join(report)+'\n')
    cards = []
    for row in gold:
        sid = row['sample_id']
        image = safe_image(IMAGES,row['image'])
        image_url = quote(os.path.relpath(image, output))
        current = {g:scores[g][sid] for g in 'ABCD'}
        error = any(not d['correct'] for d in current.values())
        improve = any(not current[a]['correct'] and current[b]['correct'] for a,b in ('AB','BC','CD','AD'))
        harm = any(current[a]['correct'] and not current[b]['correct'] for a,b in ('AB','BC','CD','AD'))
        cell = []
        for g in 'ABCD':
            p = predictions[g][sid]
            cell.append('<tr><th>'+g+'</th><td>'+html.escape(json.dumps(p['model_input']['observations'],ensure_ascii=False))+'</td><td><pre>'+html.escape(p.get('raw',{}).get('text',p.get('reason') or ''))+'</pre></td><td>'+str(current[g]['correct'])+' / '+current[g]['status']+'</td></tr>')
        from PIL import Image
        with Image.open(image) as im:
            width,height=im.size
        shapes=[]
        for box,color in ((row['target_box'],'#e53935'),(row['owner_box'],'#2196f3')):
            x,y,x2,y2=box
            shapes.append(f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" fill="none" stroke="{color}" stroke-width="1.5"/>')
        for x,y in model_input(row,'D')['observations']['anonymous_anchors']:
            shapes.append(f'<circle cx="{x}" cy="{y}" r="2.5" fill="#ffcc00" stroke="black" stroke-width=".5"/>')
        overlay=f'<details><summary>显示辅助观察叠图（仅供核验；红=目标，蓝=主体，黄=匿名锚点）</summary><svg role="img" aria-label="辅助框点叠图" viewBox="0 0 {width} {height}" style="max-width:480px;max-height:480px"><image href="{image_url}" width="{width}" height="{height}"/>'+''.join(shapes)+'</svg></details>'
        cards.append(f'<article id="{html.escape(sid)}" data-error="{int(error)}" data-improve="{int(improve)}" data-harm="{int(harm)}"><h2>{html.escape(sid)}</h2><p>配对：{html.escape(row["pair_id"])} · <a href="#{html.escape(row["pair_id"])}_{"screen" if row["frame"]=="body" else "body"}">查看配对另一题</a></p><p>{html.escape(row["question"])}（{row["frame"]}；审核答案：{row["semantic_answer"]}）</p><img loading="lazy" src="{image_url}" alt="原图">'+overlay+'<table><tr><th>组</th><th>原图像素观察</th><th>原始输出/失败</th><th>正确/状态</th></tr>'+''.join(cell)+'</table></article>')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>配对诊断只读核验</title><style>body{font:16px sans-serif;margin:24px}article{border-top:2px solid #777;margin:24px 0;padding:16px}img{max-width:480px;max-height:480px}table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{border:1px solid #aaa;padding:8px;overflow-wrap:anywhere}pre{white-space:pre-wrap}select{padding:8px}article[hidden]{display:none}</style><h1>32对 / 64题 × 四组：只读核验</h1><p>机器辅助审核；evidence_verified=false。观察均为原图像素数值，D匿名点按(x,y)排序。评分中未知/失败计错。此页面不修改标注。</p><label>筛选 <select id="filter"><option value="all">全部</option><option value="error">含错误</option><option value="improve">含改善</option><option value="harm">含退化</option></select></label>'''+''.join(cards)+'''<script>document.getElementById('filter').addEventListener('change',e=>{document.querySelectorAll('article').forEach(a=>{a.hidden=e.target.value!=='all'&&a.dataset[e.target.value]!=='1'})})</script></html>'''
    (output/'review.html').write_text(page)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs=4, required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    build(args.runs,args.out)


if __name__ == '__main__':
    main()
