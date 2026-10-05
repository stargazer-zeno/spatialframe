"""Review completed pose results without changing gold, predictions or scoring.

Usage: conda run -n spatialframe python scripts/review_pose_results.py --out NEW_DIR.
Inputs: accepted dev pairs, frozen pose inputs and compact predictions/metrics.
Outputs: independent counts, coordinate/identity consistency flags, transitions,
and a read-only page showing all 32 sources. Flags are not corrected labels.
"""
import argparse
from collections import Counter
import html
import json
import os
from pathlib import Path

from mirrorframe.io import read_jsonl, sha256, write_json
from mirrorframe.paired_diagnostic import DATA, anchors, parse, select
from mirrorframe.paired_report import unique
from mirrorframe.overlay_report import sensitivity_answer
from mirrorframe.pose_diagnostic import ROOT, GROUPS


def endpoint_flag(row):
    """Screen for contradictory named endpoints; containment is not anatomy truth."""
    joint = 'ankle' if any(w in row['question'] for w in ('鞋', '脚', '腿', '靴')) else 'wrist'
    x1, y1, x2, y2 = row['target_box']
    inside = {k: p for k, p in row['keypoints'].items()
              if k.endswith(joint) and p is not None and x1 <= p[0] <= x2 and y1 <= p[1] <= y2}
    conflict = len(inside) == 1 and next(iter(inside)).split('_')[0] != row['semantic_answer']
    return dict(joint=joint, endpoints_inside_target=inside, conflict=conflict)


def build(output):
    gold = select(read_jsonl(DATA), 'dev')
    result = ROOT / 'results'
    manifest = json.loads((ROOT / 'artifact_manifest.json').read_text())
    for name, record in manifest['files'].items():
        if sha256(ROOT / name) != record['sha256']:
            raise ValueError('delivery artifact changed: ' + name)
    inputs = json.loads((ROOT / 'inputs.json').read_text())['samples']
    metrics = json.loads((result / 'metrics.json').read_text())
    predictions = {g: unique(read_jsonl(result / f'dev_{g}.jsonl')) for g in GROUPS}
    answers, content, counts = {}, {}, {}
    for g, records in predictions.items():
        assert set(records) == {r['sample_id'] for r in gold}
        answers[g] = {sid: parse(p['raw']['text'])[0] for sid, p in records.items()}
        content[g] = {sid: sensitivity_answer(p['raw']['text']) for sid, p in records.items()}
        correct = {r['sample_id']: answers[g][r['sample_id']] == r['semantic_answer'] for r in gold}
        pairs = {r['pair_id'] for r in gold}
        counts[g] = dict(correct=sum(correct.values()),
            pairs_correct=sum(all(correct[r['sample_id']] for r in gold if r['pair_id'] == p) for p in pairs),
            format_failures=sum(parse(p['raw']['text'])[1] is not None for p in records.values()),
            fence_recoverable=sum(answers[g][sid] is None and content[g][sid] is not None for sid in records))
        assert counts[g]['correct'] == round(metrics['groups'][g]['accuracy'] * 64)
        assert counts[g]['pairs_correct'] == round(metrics['groups'][g]['pair_accuracy'] * 32)
    coordinate_checks, identity_checks = [], []
    for r in gold:
        if r['frame'] == 'screen':
            target_x = (r['target_box'][0] + r['target_box'][2]) / 2
            anchor_x = sum(p[0] for p in anchors(r)) / 2
            answer = 'left' if target_x < anchor_x else 'right' if target_x > anchor_x else 'boundary'
            coordinate_checks.append(dict(sample_id=r['sample_id'], target_x=target_x,
                anchor_x=anchor_x, margin_pixels=target_x-anchor_x,
                coordinate_answer=answer, accepted_answer=r['semantic_answer'], matches=answer == r['semantic_answer']))
        else:
            identity_checks.append(dict(sample_id=r['sample_id'], accepted_answer=r['semantic_answer'], **endpoint_flag(r)))
    changes = {}
    for a, b in [('VD', 'C'), ('C', 'P'), ('G', 'I'), ('I', 'IN')]:
        cases = []
        for r in gold:
            sid = r['sample_id']; target = r['semantic_answer']
            x, y = answers[a][sid] == target, answers[b][sid] == target
            if x == y:
                continue
            cause = 'format_only' if content[a][sid] == content[b][sid] else 'content_changed'
            cases.append(dict(sample_id=sid, change='correction' if y else 'harm',
                category=cause, before=answers[a][sid], after=answers[b][sid],
                before_content=content[a][sid], after_content=content[b][sid]))
        changes[a+'_'+b] = dict(cases=cases, categories=dict(Counter(c['category'] for c in cases)))
    audit = dict(source_sha256={str(p): sha256(p) for p in [DATA, ROOT/'protocol.json', ROOT/'inputs.json', result/'metrics.json', Path(__file__)]},
        prior_delivery_hashes_verified=len(manifest['files']), counts=counts,
        coordinate_checks=coordinate_checks, identity_checks=identity_checks, transitions=changes,
        evidence_verified=False, human_review_completed=False,
        limitation='Coordinates are checked against accepted geometry, not independent visual gold. Endpoint containment flags require human adjudication; no relabeling or corrected score.')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'audit.json', audit)
    flags = {r['sample_id'] for r in identity_checks if r['conflict']}
    bodies = sorted((r for r in gold if r['frame'] == 'body'), key=lambda r: (r['sample_id'] not in flags, r['sample_id']))
    esc = html.escape
    cards = []
    for r in bodies:
        sid = r['sample_id']
        figures = ''.join(f'<figure><figcaption>{g}</figcaption><img src="{esc(os.path.relpath(inputs[sid]["images"][g]["path"],output))}"></figure>' for g in ('A','VD','G','I'))
        lines = []
        for q in (v for v in gold if v['pair_id'] == r['pair_id']):
            qid = q['sample_id']
            lines.append(f'<h3>{esc(q["question"])}（现有答案：{q["semantic_answer"]}）</h3><table><tr><th>组</th><th>严格答案</th><th>原始输出</th></tr>')
            for g in ('A','VD','C','P','G','I','IN'):
                lines.append(f'<tr><td>{g}</td><td>{answers[g][qid]}</td><td><pre>{esc(predictions[g][qid]["raw"]["text"])}</pre></td></tr>')
            lines.append('</table>')
        flag = '待复核：目标框内命名端点与body答案冲突' if sid in flags else '未触发端点冲突筛查；不代表标注已通过'
        cards.append(f'<article id="{sid}"><h2>{sid}</h2><p>{flag}</p><div class="views">{figures}</div>'+''.join(lines)+'</article>')
    (output/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>结果复核：身份冲突与原始输出</title><style>body{font-family:sans-serif;margin:24px}article{border-top:2px solid #aaa;margin:32px 0}.views{display:flex;overflow:auto}figure{flex:0 0 480px;margin:8px}img{width:480px}td,th{border:1px solid #ccc;padding:4px}table{border-collapse:collapse}pre{white-space:pre-wrap}</style><h1>32张源图结果复核</h1><p>只读；A原图、VD/C共图、G匿名骨架、I身份骨架。端点冲突置顶。助手核查不替代用户确认，evidence_verified=false。</p>'+''.join(cards))
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    audit = build(parser.parse_args().out)
    print(json.dumps(dict(coordinate_mismatches=sum(not r['matches'] for r in audit['coordinate_checks']),
        identity_conflicts=[r['sample_id'] for r in audit['identity_checks'] if r['conflict']],
        transition_categories={k:v['categories'] for k,v in audit['transitions'].items()}),ensure_ascii=False,indent=2))
