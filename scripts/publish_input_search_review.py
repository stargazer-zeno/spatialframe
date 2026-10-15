"""Publish the frozen input-search dev comparison for online human inspection.

Usage: python scripts/publish_input_search_review.py --out NEW_DIRECTORY.
Reads verified compact dev predictions, frozen requests and accepted labels;
writes a read-only HTML page, lazy image symlinks and a reproducibility manifest.
Requires completed dev verification; never generates or changes model evidence.
"""
import argparse
import html
import json
from pathlib import Path

from mirrorframe.input_search import ROOT, gold_rows, tool_records, verify
from mirrorframe.input_search_report import verify_selection, project
from mirrorframe.input_variants import request
from mirrorframe.io import read_jsonl, sha256, write_json


def publish(output):
    protocol = verify()
    selection = verify_selection(protocol)
    checked = json.loads((ROOT / 'dev_verification.json').read_text())
    index = json.loads((ROOT / 'dev_results/run_index.json').read_text())
    if checked['raw_hashes_verified'] != index['raw_sha256']:
        raise ValueError('verification and result identities differ')
    if set(index['raw_sha256']) != set(selection['dev_groups']):
        raise ValueError('dev groups differ from frozen selection')
    gold = {r['sample_id']: r for r in gold_rows('dev')}
    records = {}
    for group, digest in index['raw_sha256'].items():
        path = ROOT / 'dev_results' / (group + '.jsonl')
        if sha256(path) != digest:
            raise ValueError('verified predictions changed')
        rows = read_jsonl(path)
        project(rows)
        if len(rows) != len(gold) or {r['sample_id'] for r in rows} != set(gold):
            raise ValueError('dev coverage differs')
        records[group] = {r['sample_id']: r for r in rows}
    inputs = json.loads((ROOT / 'inputs.json').read_text())
    tools = tool_records()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    esc = lambda value: html.escape(str(value))
    winner = selection['winners']['deployable']
    page = ['<!doctype html><html lang="zh"><meta charset="utf-8">',
            '<title>输入与提示对照核验</title>',
            '<style>body{font-family:sans-serif;max-width:1400px;margin:auto;padding:20px}article{border-top:2px solid #aaa;padding:15px}figure{display:inline-block;vertical-align:top;margin:8px}img{max-width:420px;max-height:500px}pre{white-space:pre-wrap}td,th{padding:8px;border:1px solid #aaa}table{border-collapse:collapse}button{margin:5px;padding:8px}</style>',
            '<h1>输入与提示对照：冻结选择后的开发集核验</h1>',
            '<p>只读；原80对dev与备用20对dev分开标记。同语料、辅助标注来源，非独立final。图片按需加载。改善／退化相对C0，比较对象为校准集选出的可部署方案：' + esc(winner) + '。</p>',
            '<p>冻结选择：' + esc(json.dumps(selection['winners'], ensure_ascii=False)) + '</p>',
            ''.join('<button onclick="filter(\'' + key + '\')">' + label + '</button>' for key, label in
                    [('all', '全部'), ('dev_old', '原dev'), ('dev_new', '新增dev'), ('body', '身体左右'), ('screen', '画面左右'), ('improved', '改善'), ('harmed', '退化')]),
            '<span id="count"></span>']
    images = {}
    changes = {'improved': 0, 'harmed': 0, 'same': 0}
    for sid, truth in sorted(gold.items()):
        before = records['C0'][sid]['semantic_answer'] == truth['semantic_answer']
        after = records[winner][sid]['semantic_answer'] == truth['semantic_answer']
        change = 'improved' if after and not before else 'harmed' if before and not after else 'same'
        changes[change] += 1
        item = inputs[sid]
        page.append(f'<article data-frame="{esc(truth["frame"])}" data-split="{esc(item["split"])}" data-change="{change}"><h2>{esc(sid)}</h2><p>{esc(item["split"])} · {esc(truth["question"])}</p><p>审核答案：{esc(truth["semantic_answer"])}；自动工具状态：{esc(tools[sid]["status"])}</p>')
        views = {}
        for group in selection['dev_groups']:
            payload = request(item, group, tools[sid])
            path = Path(payload['image']).resolve()
            digest = sha256(path)
            if digest != records[group][sid]['image_sha256']:
                raise ValueError('prediction pixels changed')
            name = digest + path.suffix
            views.setdefault(name, []).append(group)
            if name not in images:
                (output / 'images' / name).symlink_to(path)
                images[name] = {'source': str(path), 'sha256': digest}
        for name, groups in views.items():
            page.append('<figure><figcaption>' + esc(', '.join(groups)) + '</figcaption><img loading="lazy" src="images/' + esc(name) + '"></figure>')
        page.append('<table><tr><th>条件</th><th>答案</th><th>实际token／原始输出／提示</th></tr>')
        for group in selection['dev_groups']:
            row = records[group][sid]
            payload = request(item, group, tools[sid])
            correct = row['semantic_answer'] == truth['semantic_answer']
            page.append('<tr><td>' + esc(group) + '</td><td>' + esc(row['semantic_answer']) + (' ✓' if correct else ' ✗') + '</td><td>' + esc(row['raw']['generated_tokens']) + '<details><summary>查看原始输出与实际提示</summary><pre>' + esc(row['raw']['text']) + '</pre><pre>' + esc(payload['prompt']) + '</pre></details></td></tr>')
        page.append('</table></article>')
    page.append("<script>function filter(v){let n=0;document.querySelectorAll('article').forEach(a=>{let show=v==='all'||a.dataset.frame===v||a.dataset.split===v||a.dataset.change===v;a.hidden=!show;if(show)n++;});document.getElementById('count').textContent=n+'题';}filter('all');</script></html>")
    document = '\n'.join(page)
    (output / 'index.html').write_text(document)
    (ROOT / 'dev_results/review.html').write_text(document)
    write_json(ROOT / 'online_review.json', dict(output=str(output / 'index.html'),
        html_sha256=sha256(output / 'index.html'), generator_sha256=sha256(__file__),
        raw_sha256=index['raw_sha256'], selection_sha256=sha256(ROOT / 'selection.json'),
        images=images, cards=len(gold), changes=changes, read_only=True,
        url='http://127.0.0.1:8766/input-search/index.html',
        access='Requires existing SSH port8766 forwarding; client mapping may differ.'))
    print(output / 'index.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='/tmp/spatialframe-online-review/input-search')
    publish(parser.parse_args().out)
