"""Recompute nine-group overlay diagnostic and publish a read-only review package.

Usage: python -m mirrorframe.overlay_report --run RUN --out NEW_DIRECTORY.
Inputs: frozen protocol, accepted dev gold and complete actual raw inference;
outputs compact raw predictions, source-group metrics, transitions, audits and
HTML linking original and exact model overlay PNGs. No output is gold-repaired.
"""
import argparse
import html
import json
import os
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from .evaluate import bootstrap
from .io import read_jsonl, write_json, write_jsonl, sha256
from .paired_diagnostic import DATA, model_input, select, parse
from .paired_report import score, transitions, unique
from .overlay_diagnostic import ROOT, GROUPS, COMPARISONS, verify


def sensitivity_answer(text):
    """Posthoc only: remove an exact JSON code fence; never alter primary scoring."""
    answer, reason = parse(text)
    if reason:
        stripped=text.strip()
        if stripped.startswith('```json') and stripped.endswith('```'):
            answer, _ = parse(stripped[7:-3].strip())
    return answer


def pair_transition(gold, before, after):
    a, b = unique(before), unique(after)
    pairs = defaultdict(list)
    for row in gold:
        pairs[row['pair_id']].append(row)
    counts = defaultdict(int)
    clusters = defaultdict(list)
    for rows in pairs.values():
        x = int(all(a[r['sample_id']]['correct'] for r in rows))
        y = int(all(b[r['sample_id']]['correct'] for r in rows))
        counts[f'{x}_to_{y}'] += 1
        clusters[rows[0]['source_group']].append(y-x)
    return dict(wrong_to_right=counts['0_to_1'], right_to_wrong=counts['1_to_0'],
                both_wrong=counts['0_to_0'], both_right=counts['1_to_1'],
                net_accuracy_change=(counts['0_to_1']-counts['1_to_0'])/len(pairs),
                net_change_ci95=bootstrap(clusters))


def load(run):
    verify()
    run = Path(run)
    protocol = json.loads((ROOT/'protocol.json').read_text())
    config = json.loads((run/'config.json').read_text())
    if config['protocol'] != protocol or config['protocol_sha256'] != sha256(ROOT/'protocol.json'):
        raise ValueError('run does not match frozen protocol')
    if config.get('execution_backend') == 'cpu':
        cpu_protocol=json.loads((ROOT/'cpu_protocol.json').read_text())
        if config['cpu_protocol'] != cpu_protocol or config['cpu_protocol_sha256'] != sha256(ROOT/'cpu_protocol.json'):
            raise ValueError('CPU backend registration mismatch')
        if sha256(run/'source_snapshot'/'overlay_cpu.py') != cpu_protocol['runner_sha256']:
            raise ValueError('CPU source snapshot mismatch')
    if json.loads((run/'status.json').read_text()) != dict(status='complete', smoke_records=36, dev_records=576):
        raise ValueError('run incomplete; do not deliver partial groups')
    inputs = json.loads((ROOT/'inputs.json').read_text())['samples']
    rows = read_jsonl(DATA)
    records = {}
    for split in ('smoke','dev'):
        gold = select(rows,split)
        for g, spec in GROUPS.items():
            predictions = read_jsonl(run/f'{split}_{g}.jsonl')
            by_id = unique(predictions)
            if set(by_id) != {r['sample_id'] for r in gold}:
                raise ValueError('missing, duplicate or unexpected prediction IDs')
            for row in gold:
                sid = row['sample_id']
                p = by_id[sid]
                if p['model_input'] != model_input(row,spec['text']) or p['group'] != g:
                    raise ValueError('input allowlist mismatch')
                if p['prompt_sha256'] != inputs[sid]['groups'][g]['prompt_sha256']:
                    raise ValueError('wrong prompt supplied')
                if p['image_sha256'] != inputs[sid]['images'][spec['image']]['sha256']:
                    raise ValueError('wrong image supplied')
                if split == 'smoke' and (p.get('reason') or parse(p.get('raw',{}).get('text',''))[1]):
                    raise ValueError('smoke gate failed')
            if split == 'dev':
                records[g] = predictions
    return records, config


def calculate(gold, records):
    metrics, details = {}, {}
    for g in GROUPS:
        metrics[g], details[g] = score(gold, records[g])
    comparisons = {}
    for a,b in COMPARISONS:
        result = transitions(gold, details[a], details[b])
        result['frames'] = {f:transitions([r for r in gold if r['frame']==f],details[a],details[b]) for f in ('body','screen')}
        result['pairs'] = pair_transition(gold,details[a],details[b])
        comparisons[a+'_'+b] = result
    return dict(groups=metrics, comparisons=comparisons, evidence_verified=False,
                scope='Exploratory development diagnostic on previously exposed assisted labels; intervals unadjusted for multiple comparisons.'), details


def audits(gold, records, details):
    indexed = {g:unique(v) for g,v in details.items()}
    coordinate_cases = []
    for row in gold:
        if row['frame'] != 'screen':
            continue
        obs = model_input(row,'D')['observations']
        box, pts = obs['target_box'], obs['anonymous_anchors']
        x, center = (box[0]+box[2])/2, (pts[0][0]+pts[1][0])/2
        geometry = 'left' if x<center else 'right' if x>center else 'unknown'
        coordinate_cases.append(dict(sample_id=row['sample_id'], target_x=x, anchor_x=center,
            geometry_answer=geometry, accepted_answer=row['semantic_answer'],
            model_answers={g:indexed[g][row['sample_id']]['answer'] for g in GROUPS}))
    historical = {}
    for g in ('A','D'):
        previous = unique(read_jsonl(Path('artifacts/paired_diagnostic_v3/results')/f'predictions_{g}.jsonl'))
        current = unique(records[g])
        changed = [sid for sid in current if current[sid]['raw']['text'] != previous[sid]['raw']['text']]
        historical[g] = dict(changed_raw_output_count=len(changed), changed_sample_ids=changed,
                             historical_sha256=sha256(Path('artifacts/paired_diagnostic_v3/results')/f'predictions_{g}.jsonl'))
    return dict(coordinate_cases=coordinate_cases, historical_reproduction=historical,
                geometry_agrees_with_accepted=sum(c['geometry_answer']==c['accepted_answer'] for c in coordinate_cases),
                geometry_disagreements={g:sum(c['model_answers'][g]!=c['geometry_answer'] for c in coordinate_cases) for g in GROUPS},
                attribution='Correctness transitions do not uniquely establish the model internal failure cause.', evidence_verified=False)


def page(output, gold, records, details):
    inputs = json.loads((ROOT/'inputs.json').read_text())['samples']
    scores = {g:unique(v) for g,v in details.items()}
    predictions = {g:unique(v) for g,v in records.items()}
    cards = []
    for row in gold:
        sid = row['sample_id']
        current = {g:scores[g][sid] for g in GROUPS}
        error = any(not d['correct'] for d in current.values())
        improve = not current['V0']['correct'] and current['VD']['correct']
        harm = current['V0']['correct'] and not current['VD']['correct']
        figures=[]
        for g,label in [('A','原图：A/D/V0/T/R'),('B','实际输入：VB'),('C','实际输入：VC'),('D','实际输入：VD/H')]:
            url=quote(os.path.relpath(inputs[sid]['images'][g]['path'],output))
            figures.append(f'<figure><img loading="lazy" src="{url}" alt="{label}"><figcaption>{label}</figcaption></figure>')
        cells=[]
        for g in GROUPS:
            p=predictions[g][sid]
            cells.append(f'<tr><th>{g}</th><td>{html.escape(GROUPS[g]["label"])}</td><td><pre>{html.escape(p.get("raw",{}).get("text",p.get("reason") or ""))}</pre></td><td>{current[g]["correct"]} / {current[g]["status"]}</td></tr>')
        observations = html.escape(json.dumps(model_input(row,'D')['observations'],ensure_ascii=False))
        cards.append(f'<article id="{sid}" data-error="{int(error)}" data-improve="{int(improve)}" data-harm="{int(harm)}"><h2>{sid}</h2><p>{html.escape(row["question"])} · {row["frame"]} · 审核答案：{row["semantic_answer"]}</p><div class="images">'+''.join(figures)+f'</div><details><summary>相同数值观察</summary><pre>{observations}</pre></details><table><tr><th>组</th><th>条件</th><th>原始输出</th><th>正确／状态</th></tr>'+''.join(cells)+'</table></article>')
    document='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>框点叠图九组实际对照</title><style>body{font:16px sans-serif;margin:24px}article{border-top:2px solid #777;padding:20px 0}.images{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0}img{max-width:420px;max-height:420px}figcaption{padding:8px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #aaa;padding:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}article[hidden]{display:none}select{padding:8px}</style><h1>32对／64题 × 九组：实际输入与原始输出</h1><p>红框=目标，蓝框=主体，黄点=匿名肩或髋点。叠图为实际送入模型的PNG；一题只输入一张图。无身体侧别标签。辅助审核，evidence_verified=false；既有开发集有历史暴露。</p><p><a href="report_zh.md">结果表</a> · <a href="metrics.json">全部指标</a> · <a href="audit.json">数值与复现审计</a></p><label>筛选 <select id="filter"><option value="all">全部</option><option value="error">任一组错误</option><option value="improve">V0→VD改善</option><option value="harm">V0→VD退化</option></select></label>'''+''.join(cards)+'''<script>document.getElementById('filter').addEventListener('change',e=>document.querySelectorAll('article').forEach(a=>a.hidden=e.target.value!=='all'&&a.dataset[e.target.value]!=='1'))</script></html>'''
    (output/'review.html').write_text(document)


def build(run, output):
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    records, config=load(run)
    gold=select(read_jsonl(DATA),'dev')
    results, details=calculate(gold,records)
    output.mkdir(parents=True)
    for g,predictions in records.items():
        write_jsonl(output/f'predictions_{g}.jsonl',predictions)
    write_json(output/'metrics.json',results)
    write_json(output/'audit.json',audits(gold,records,details))
    write_json(output/'run_index.json',dict(path=str(run), config=config,
        raw_files={f'{s}_{g}.jsonl':sha256(Path(run)/f'{s}_{g}.jsonl') for s in ('smoke','dev') for g in GROUPS},
        full_runs_synced_to_git=False, derived_images_synced_to_git=False))
    # Keep the smoke evidence compact and available without ignored full runs.
    for g in GROUPS:
        write_jsonl(output/f'smoke_{g}.jsonl',read_jsonl(Path(run)/f'smoke_{g}.jsonl'))
    page(output,gold,records,details)
    lines=['# 提示与真实框点叠图开发对照', '',
           '用途：展示冻结九组真实推理及来源分组统计。使用：结合review.html、metrics.json和run_index.json核查；输入为原始模型输出，结果不经gold修复。', '',
           '32对已暴露开发样本；机器辅助审核，evidence_verified=false。不构成独立final或训练收益证据。', '',
           '|组|条件|整体正确|body正确|screen正确|两题均正确|', '|---|---|---|---|---|---|']
    for g,m in results['groups'].items():
        lines.append(f'|{g}|{GROUPS[g]["label"]}|{round(m["accuracy"]*64)}/64 ({m["accuracy"]:.1%})|{round(m["frames"]["body"]["accuracy"]*32)}/32|{round(m["frames"]["screen"]["accuracy"]*32)}/32|{round(m["pair_accuracy"]*32)}/32 ({m["pair_accuracy"]:.1%})|')
    lines.extend(['', '|比较|纠错|致错|单题净变化|95%区间|配对净变化|配对95%区间|','|---|---|---|---|---|---|---|'])
    for name,c in results['comparisons'].items():
        lines.append(f'|{name}|{c["wrong_to_right"]}|{c["right_to_wrong"]}|{c["net_accuracy_change"]:+.1%}|{c["net_change_ci95"]}|{c["pairs"]["net_accuracy_change"]:+.1%}|{c["pairs"]["net_change_ci95"]}|')
    lines.extend(['', '区间按source_group聚类bootstrap 2000次，seed=20260920；多组探索性对照未做多重比较校正。所有未知、非法格式和推理失败计错。V0→VD隔离完整视觉叠图效应，T→H隔离已有数值观察上的叠图效应，D→T隔离说明提示效应，T→R隔离画面规则提示效应。A→VD同时包含提示改变，只作为实际基线比较。', '',
                  '本套执行后端：'+config.get('execution_backend','cuda')+'；全部组使用同一后端、bfloat16。跨CPU/GPU的历史复现差异单独记录，不混合两种后端的预测或耗时。', '',
                  '模型与解码预算沿用v3；单题单图，不训练。叠图尺寸不变，不添加左右身份、坐标数字或答案文字。完整提示、颜色、线宽和半径见../protocol.json；精确输入图像与提示哈希见../inputs.json。', '',
                  '[实际图像与输出核验页](review.html)；[完整指标与成本](metrics.json)；[坐标与历史复现审计](audit.json)。'])
    (output/'report_zh.md').write_text('\n'.join(lines)+'\n')
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    results=build(args.run,args.out)
    print(json.dumps({g:dict(accuracy=m['accuracy'],pair_accuracy=m['pair_accuracy'],frames=m['frames'],status=m['status_counts']) for g,m in results['groups'].items()},indent=2))


if __name__ == '__main__':
    main()
