"""Strictly audit and score all 19 actual visual SFT evaluation cells.

Usage: python -m mirrorframe.visual_sft_report --runs RUN ... --output NEW_DIR.
Accepts complete independently executed runs; derives integer scores from raw,
clustered development intervals, paired comparisons and a small read-only page.
No model inference, relabeling or checkpoint selection occurs here.
"""
import argparse
from collections import Counter, defaultdict
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

from .io import read_jsonl, sha256, write_json
from .input_variants import parse
from .paired_report import score, transitions
from .overlay_report import pair_transition
from .visual_sft_eval import prepared, checkpoint_identity, payload, unique, SPLITS
from .visual_training_prep import MATRIX


def integer_counts(gold, records):
    """Independently parse exact JSON, protecting against cached answer drift."""
    class ObjectPairs(list):
        """Distinguish JSON objects from ordinary JSON arrays during decoding."""
    indexed = unique(records)
    values = defaultdict(list)
    correct = 0
    for row in gold:
        raw = indexed[row['question_id']]['raw']['text']
        try:
            pairs = json.loads(raw, object_pairs_hook=ObjectPairs)
            valid = (isinstance(pairs, ObjectPairs) and len(pairs) == 1 and
                     pairs[0][0] == 'semantic_answer' and pairs[0][1] in ('left', 'right', 'unknown'))
            answer = pairs[0][1] if valid else None
        except (ValueError, TypeError, IndexError, KeyError):
            answer = None
        ok = int(answer == row['semantic_answer'])
        correct += ok
        values[row['pair_id']].append(ok)
    return correct, sum(all(v) for v in values.values())


def summarize(gold, records):
    converted = [dict(r, sample_id=r['question_id']) for r in records]
    truth = [dict(r, sample_id=r['question_id']) for r in gold]
    metrics, detail = score(truth, converted)
    correct, pairs = integer_counts(gold, records)
    if correct != sum(d['correct'] for d in detail) or pairs != round(metrics['pair_accuracy']*metrics['pair_n']):
        raise ValueError('independent integer counts disagree')
    metrics.update(correct=correct, pair_correct=pairs)
    indexed = unique(records)
    metrics['body_recall'] = {}
    for side in ('left', 'right'):
        subset = [r for r in gold if r['frame'] == 'body' and r['semantic_answer'] == side]
        num = sum(indexed[r['question_id']]['semantic_answer'] == side for r in subset)
        metrics['body_recall'][side] = dict(n=len(subset), correct=num, recall=num/len(subset) if subset else None)
    metrics['parts'] = {part: dict(n=len(rr), correct=sum(indexed[r['question_id']]['semantic_answer'] == r['semantic_answer'] for r in rr))
                        for part in ('upper', 'lower') if (rr := [r for r in gold if r['part'] == part])}
    metrics['prediction_distribution'] = dict(Counter(str(r['semantic_answer']) for r in records))
    return metrics, detail


def audit_run(directory):
    run = Path(directory)
    config = json.loads((run/'config.json').read_text())
    state = json.loads((run/'status.json').read_text())
    os.chdir(config['resource_root'])
    if state['status'] != 'complete' or sha256(run/'predictions.jsonl') != state['raw_sha256']:
        raise ValueError('run incomplete or changed: '+str(run))
    protocol, items, views, variants = prepared(config['questions'], config['views'], config['protocol'],
                                              config['group'], config['variants'], config['splits'])
    if sha256(config['protocol']) != config['protocol_sha256'] or sha256(config['views']) != config['views_sha256']:
        raise ValueError('run inputs changed')
    if config['adapter'] != checkpoint_identity(config['adapter']['path']):
        raise ValueError('checkpoint changed')
    records = read_jsonl(run/'predictions.jsonl')
    indexed = {(r['question_id'], r['variant']): r for r in records}
    expected = {(r['question_id'], v) for r in items for v in variants}
    if len(indexed) != len(records) or set(indexed) != expected or state['completed'] != len(expected):
        raise ValueError('missing/duplicate/unexpected predictions')
    for item in items:
        obs = views[item['question_id']]
        for variant in variants:
            record = indexed[item['question_id'], variant]
            if record['group'] != config['group'] or record['model_input'] != payload(item, obs, variant):
                raise ValueError('runtime allowlist mismatch')
            for key, value in [('question_version', item['question_version']),
                               ('execution_key', obs['execution_key']), ('execution_sha256', obs['execution_sha256']),
                               ('image_sha256', obs['views'][variant]['image_sha256'])]:
                if record[key] != value:
                    raise ValueError('runtime input identity mismatch: '+key)
            if (record['semantic_answer'], record['reason']) != parse(record['raw']['text'], 'C0'):
                raise ValueError('raw strict reparse differs')
            if record['raw']['generated_tokens'] > 256:
                raise ValueError('output budget exceeded')
    return config, items, views, records


def comparisons_available(cells):
    pairs = []
    for group, variants in MATRIX.items():
        pairs.extend(((group, 'C0'), (group, v)) for v in variants if v != 'C0')
    pairs.extend((('V640', before), ('V640', after)) for before, after in
                 [('T', 'V2'), ('V2', 'V3'), ('V3', 'V4'), ('V2', 'VT')])
    for a, b, vv in [('V320', 'V320-Repeat', ('C0', 'V2')),
                     ('V320', 'V640', ('C0', 'V2')), ('V320-Repeat', 'V640', ('C0', 'V2')),
                     ('R640', 'V640', ('C0', 'V2')), ('T640', 'V640', ('C0', 'T', 'V2')),
                     ('V640', 'D640', ('C0', 'V2', 'V3'))]:
        pairs.extend(((a, v), (b, v)) for v in vv)
    return [(a, b) for a, b in pairs if a in cells and b in cells]


def report(runs, output):
    runs = [str(Path(p).resolve()) for p in runs]
    output = str(Path(output).resolve())
    cells = {}; identities = {}; all_inputs = {}; all_views = {}; run_index = []
    manifest_hash = protocol_hash = None
    for run in runs:
        config, items, views, records = audit_run(run)
        if manifest_hash not in (None, config['question_manifest_sha256']) or protocol_hash not in (None, config['protocol_sha256']):
            raise ValueError('cross-run frozen input identity mismatch')
        manifest_hash = config['question_manifest_sha256']; protocol_hash = config['protocol_sha256']
        group = config['group']
        if group in identities and identities[group] != config['adapter']:
            raise ValueError('multiple checkpoints for same training group')
        identities[group] = config['adapter']
        for variant in config['variants']:
            key = group, variant
            if key not in cells: cells[key] = {}
            for r in records:
                if r['variant'] == variant:
                    if r['question_id'] in cells[key]: raise ValueError('overlapping runs')
                    cells[key][r['question_id']] = r
        for item in items: all_inputs[item['question_id']] = item
        all_views.update(views)
        run_index.append(dict(path=str(Path(run).resolve()), config=config,
                              raw_sha256=sha256(Path(run)/'predictions.jsonl')))
    expected_cells = {(g, v) for g, vs in MATRIX.items() for v in vs}
    if set(cells) != expected_cells:
        raise ValueError('complete 19-cell matrix required')
    questions = Path(run_index[0]['config']['questions'])
    labels = unique(read_jsonl(questions/'supervision.jsonl'))
    for qid, item in all_inputs.items():
        if labels[qid]['question_version'] != item['question_version'] or labels[qid]['accepted'] is not True:
            raise ValueError('stale or unaccepted evaluation supervision')
    gold = [dict(r, semantic_answer=labels[qid]['semantic_answer']) for qid, r in all_inputs.items()]
    expected_ids = set(all_inputs)
    if any(set(rr) != expected_ids for rr in cells.values()):
        raise ValueError('all cells must have the same complete denominator')
    if set(r['split'] for r in gold) != set(SPLITS): raise ValueError('missing evaluation split')
    metrics = {}; comparisons = {}; details = {}
    partitions = {s: [r for r in gold if r['split'] == s] for s in SPLITS}
    for name, reserve in [('old_dev_original80', False), ('old_dev_added20', True)]:
        partitions[name] = [r for r in gold if r['split'] == 'old_dev' and
                            ('reserve_pairs.jsonl' in labels[r['question_id']]['label_origin']) == reserve]
    tool_coverage = {}
    for split, subset in list(partitions.items()):
        if not subset: continue
        metrics[split] = {}; comparisons[split] = {}; details[split] = {}
        truth = [dict(r, sample_id=r['question_id']) for r in subset]
        for key, rr in cells.items():
            selected = [rr[r['question_id']] for r in subset]
            m, d = summarize(subset, selected)
            m['tool_fallbacks'] = sum(r['fallback'] for r in selected)
            metrics[split]['/'.join(key)] = m; details[split][key] = d
        for a, b in comparisons_available(cells):
            comparisons[split]['/'.join(a)+'__'+'/'.join(b)] = dict(
                **transitions(truth, details[split][a], details[split][b]),
                pairs=pair_transition(truth, details[split][a], details[split][b]))
        tool_rows = [json.loads(Path(all_views[r['question_id']]['execution_file']).read_text())['tool'] for r in subset]
        tool_coverage[split] = dict(status=dict(Counter(t['status'] for t in tool_rows)),
                                   failures=dict(Counter(str(t.get('error') or t.get('failure_kind')) for t in tool_rows if t['status'] != 'ok')),
                                   replay_component_calls=sum(len(t.get('calls', [])) for t in tool_rows),
                                   replay_component_seconds=sum(sum(c.get('seconds', 0) for c in t.get('calls', [])) for t in tool_rows),
                                   note='Per-question replay of preserved actual tools; shared executions not new calls')
        available_pairs = defaultdict(list)
        for row in subset:
            available_pairs[row['pair_id']].append(row)
        matched = [r for pair in available_pairs.values() if all(not all_views[x['question_id']]['views']['V2']['fallback'] for x in pair) for r in pair]
        if matched:
            metrics[split]['matched_tool_available'] = {name: summarize(matched, [rr[r['question_id']] for r in matched])[0]
                for key, rr in cells.items() if (name := '/'.join(key)) in ('V640/C0','V640/V2','V640/V3','V640/T')}
    # Predeclared ranking: pair correctness, total correctness, observed cost,
    # then representation simplicity. No held-out evaluation enters selection.
    cal = [r for r in gold if r['split'] == 'calibration']
    candidates = []
    for variant in ('V1', 'V2', 'V3', 'V4'):
        m = metrics['calibration']['V640/'+variant]
        render_seconds = sum(all_views[r['question_id']]['views'][variant]['render_seconds'] for r in cal)
        candidates.append(dict(variant=variant, pair_correct=m['pair_correct'], correct=m['correct'],
                               render_component_seconds=render_seconds,
                               cost_note='Per-question cached render component; shared detector/pose identical across actions'))
    ranked = sorted(candidates, key=lambda r: (-r['pair_correct'], -r['correct'], r['render_component_seconds'], ('V1','V2','V3','V4').index(r['variant'])))
    best = ranked[0]['variant']; base = cells['V640', best]
    actions = [best]
    for candidate in ranked[1:]:
        other = cells['V640', candidate['variant']]
        candidate['complementary_corrections'] = sum(base[r['question_id']]['semantic_answer'] != r['semantic_answer'] and other[r['question_id']]['semantic_answer'] == r['semantic_answer'] for r in cal)
        candidate['harms_vs_primary'] = sum(base[r['question_id']]['semantic_answer'] == r['semantic_answer'] and other[r['question_id']]['semantic_answer'] != r['semantic_answer'] for r in cal)
        if len(actions) < 2 and candidate['complementary_corrections'] > 0:
            actions.append(candidate['variant'])
    selection = dict(checkpoint='V640 final', actions=actions, basis='calibration only', candidates=candidates,
                     rule='Calibration pair_correct, total_correct, lower actual render component cost, simpler representation; second action requires complementary correction; V2 remains fallback when differences judged unclear',
                     train_opportunity_analysis='not run; no train answer predictions in this evaluation')
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    write_json(out/'metrics.json', dict(metrics=metrics, comparisons=comparisons, action_selection=selection, tool_coverage=tool_coverage,
                evidence_verified=False, scope='Single-seed historically exposed same-corpus development; exploratory intervals'))
    write_json(out/'run_index.json', run_index)
    write_json(out/'verification.json', dict(status='passed', cells=19, questions=len(gold),
                answers=len(gold)*19, checks=['complete matrix and accepted denominator', 'strict raw reparse',
                'independent integer scoring', 'checkpoint hashes', 'image/prompt/question identity', 'no model label input'],
                bootstrap=dict(unit='source_group', repetitions=2000, seed=20260920)))
    lines = ['# 六组视觉辅助SFT开发实验', '', '用途：核对实际raw、同源配对指标、表示和数据量消融。来源为辅助标注；evidence_verified=false。', '',
             '|划分|组/表示|正确/题数|两题均正确/图数|格式失败|', '|---|---|---|---|---|']
    for split, values in metrics.items():
        for name, m in values.items():
            if name == 'matched_tool_available': continue
            lines.append(f"|{split}|{name}|{m['correct']}/{m['n']}|{m['pair_correct']}/{m['pair_n']}|{m['status_counts'].get('format_failure',0)}|")
    lines += ['', '只按校准选择后续Agent动作：'+', '.join(actions)+'；起点固定V640。',
              '区间按source_group配对bootstrap 2000次，seed20260920，属于探索性开发区间。所有unknown和格式失败计错；不按工具成功过滤主分母。',
              '新评价来自同语料，不能宣称独立泛化。稀疏/密集同时改变可见信息及密度，不能概括为标记越多越好。',
              '本报告只统计模型回答组件成本，训练成本应合并实际训练日志；缓存工具不是本次在线执行，组件时间不称在线延迟。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write_page(out, gold, cells)
    write_json(out/'manifest.json', dict(files={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print('Reported', len(gold)*19, 'answers', flush=True)


def write_page(out, gold, cells):
    """Reuse the existing static article/filter/relative image link pattern."""
    cards = []
    for row in gold:
        qid = row['question_id']
        c0 = cells['V640','C0'][qid]['semantic_answer'] == row['semantic_answer']
        v2 = cells['V640','V2'][qid]['semantic_answer'] == row['semantic_answer']
        change = 'improve' if v2 and not c0 else 'harm' if c0 and not v2 else 'same'
        images = []
        for variant in MATRIX['V640']:
            record = cells['V640',variant][qid]
            src = quote(os.path.relpath(Path(record['model_input']['image']).resolve(), out.resolve()))
            images.append('<figure><figcaption>'+variant+'</figcaption><img loading="lazy" src="'+src+'"></figure>')
        texts = {g+'/'+v:dict(answer=rr[qid]['semantic_answer'], correct=rr[qid]['semantic_answer']==row['semantic_answer'], raw=rr[qid]['raw']['text']) for (g,v),rr in cells.items()}
        cards.append('<article data-change="'+change+'" data-split="'+row['split']+'"><h3>'+html.escape(qid)+' · '+row['split']+'</h3><p>'+html.escape(row['question'])+'；标签 '+row['semantic_answer']+'</p><div class="imgs">'+''.join(images)+'</div><details><summary>19单元真实回答</summary><pre>'+html.escape(json.dumps(texts, ensure_ascii=False, indent=2))+'</pre></details></article>')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>六组视觉辅助SFT核验</title><style>body{font:16px sans-serif;margin:24px}article{border-top:1px solid #aaa;padding:12px}.imgs{display:flex;flex-wrap:wrap}figure{width:28%;margin:8px}img{max-width:100%;max-height:350px}pre{white-space:pre-wrap}</style><h1>六组视觉辅助SFT逐题结果</h1><p>辅助标注开发结果；evidence_verified=false。变化为V640 C0→V2。</p><a href="metrics.json">完整指标</a><select id="change"><option value="all">全部变化</option><option value="improve">改善</option><option value="harm">退化</option><option value="same">不变</option></select><select id="split"><option value="all">全部划分</option><option>calibration</option><option>old_dev</option><option>new_eval</option></select>'''+''.join(cards)+'''<script>function filter(){document.querySelectorAll('article').forEach(x=>x.hidden=(change.value!=='all'&&x.dataset.change!==change.value)||(split.value!=='all'&&x.dataset.split!==split.value))}document.querySelectorAll('select').forEach(x=>x.onchange=filter)</script></html>'''
    (out/'review.html').write_text(page)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(); report(args.runs, args.output)
