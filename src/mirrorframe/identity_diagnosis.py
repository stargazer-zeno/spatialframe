"""CPU-only diagnosis of frozen BASE/A/G/I answers against accepted labels.

Usage: python -m mirrorframe.identity_diagnosis --out NEW_DIRECTORY.
Reads versioned labels and compact old predictions; saves label-only groups before
reading predictions, then counts, source-cluster intervals and a static review page.
No inference, training, new annotation or model-input generation is performed.
"""
import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import io
import json
from pathlib import Path
import socket
import subprocess

import numpy as np
from PIL import Image

GROUPS = ('BASE', 'A', 'G', 'I')
COMPARISONS = (('BASE', 'A'), ('A', 'G'), ('G', 'I'))
STATES = ('both_correct', 'body_only', 'screen_only', 'both_wrong')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


class ObjectPairs(list):
    """Keep duplicate JSON keys and distinguish objects from arrays."""


def parse(text):
    try:
        obj = json.loads(text, object_pairs_hook=ObjectPairs)
        if isinstance(obj, ObjectPairs) and len(obj) == 1 and obj[0][0] == 'semantic_answer' and obj[0][1] in ('left', 'right', 'unknown'):
            return obj[0][1]
    except (ValueError, TypeError, IndexError):
        pass
    return None


def unique(values):
    result = {v['sample_id']: v for v in values}
    if len(result) != len(values):
        raise ValueError('duplicate sample IDs')
    return result


def label_groups(main, reserve):
    """Freeze label-derived groups without accepting predictions as an argument."""
    unique(main + reserve)
    selected = []
    for origin, source in [('main', main), ('reserve', reserve)]:
        for r in source:
            if origin == 'main' and r['split'] == 'train':
                continue
            t = {k: r[k] for k in ('sample_id', 'pair_id', 'source_group', 'frame', 'semantic_answer', 'body_identity')}
            t['cohort'] = 'calibration' if r['split'] == 'train' else 'dev_old' if origin == 'main' else 'dev_new'
            selected.append(t)
    paired = defaultdict(dict)
    for r in selected:
        if r['frame'] in paired[r['pair_id']]:
            raise ValueError('duplicate pair frame')
        paired[r['pair_id']][r['frame']] = r
    for pair in paired.values():
        if set(pair) != {'body', 'screen'}:
            raise ValueError('incomplete pair')
        b, s = pair['body'], pair['screen']
        if b['body_identity'] != s['body_identity'] or b['semantic_answer'] != b['body_identity'] or b['source_group'] != s['source_group'] or b['cohort'] != s['cohort']:
            raise ValueError('inconsistent paired labels')
        relation = 'same' if b['body_identity'] == s['semantic_answer'] else 'opposite'
        for r in pair.values():
            r['relation'] = relation
    subsets = {}
    for split in ('calibration', 'dev', 'dev_old', 'dev_new'):
        pool = [r for r in selected if r['cohort'] == split or split == 'dev' and r['cohort'].startswith('dev_')]
        subsets[split] = [r['sample_id'] for r in pool]
        for relation in ('same', 'opposite'):
            subsets[split + '/' + relation] = [r['sample_id'] for r in pool if r['relation'] == relation]
    return dict(definitions={'relation': 'body_identity == screen semantic_answer: same; otherwise opposite', 'attributes_not_inferred': ['occlusion', 'orientation', 'limb_type', 'difficulty'], 'label_only_before_predictions': True}, records=selected, subsets=subsets)


def pair_states(gold, answers):
    paired = defaultdict(dict)
    for r in gold:
        paired[r['pair_id']][r['frame']] = answers[r['sample_id']] == r['semantic_answer']
    if any(set(v) != {'body', 'screen'} for v in paired.values()):
        raise ValueError('pair subset must contain both frames')
    return {p: 'both_correct' if v['body'] and v['screen'] else 'body_only' if v['body'] else 'screen_only' if v['screen'] else 'both_wrong' for p, v in paired.items()}


def score(gold, answers):
    states = pair_states(gold, answers)
    correct = sum(answers[r['sample_id']] == r['semantic_answer'] for r in gold)
    frame = {}
    for f in ('body', 'screen'):
        subset = [r for r in gold if r['frame'] == f]
        frame[f] = dict(n=len(subset), correct=sum(answers[r['sample_id']] == r['semantic_answer'] for r in subset), prediction_distribution=dict(Counter(str(answers[r['sample_id']]) for r in subset)), side_recall={side: dict(n=sum(r['semantic_answer'] == side for r in subset), correct=sum(r['semantic_answer'] == side and answers[r['sample_id']] == side for r in subset)) for side in ('left', 'right')})
    paired = defaultdict(dict)
    for r in gold:
        paired[r['pair_id']][r['frame']] = r
    relation_correct = relation_double_wrong = 0
    for pid, pair in paired.items():
        b, s = pair['body'], pair['screen']
        bp, sp = answers[b['sample_id']], answers[s['sample_id']]
        valid = bp in ('left','right') and sp in ('left','right')
        consistent = valid and (bp == sp) == (b['semantic_answer'] == s['semantic_answer'])
        relation_correct += consistent
        relation_double_wrong += consistent and states[pid] == 'both_wrong'
    return dict(relation_consistent_pairs=relation_correct, relation_consistent_but_both_wrong=relation_double_wrong, n=len(gold), correct=correct, pair_n=len(states), pair_correct=sum(s == 'both_correct' for s in states.values()), pair_states=dict(Counter(states.values())), frames=frame, format_failures=sum(answers[r['sample_id']] is None for r in gold))


def bootstrap(values, seed=20260920):
    """Cluster-weighted ratio interval; values maps source group to (delta, n)."""
    if not values:
        return None
    array = np.asarray([values[k] for k in sorted(values)], dtype=float)
    indices = np.random.default_rng(seed).integers(0, len(array), (2000, len(array)))
    samples = array[indices].sum(axis=1)
    return np.quantile(samples[:, 0] / samples[:, 1], [.025, .975]).tolist()


def compare(gold, before, after):
    old, new = pair_states(gold, before), pair_states(gold, after)
    fixes, harms = [], []
    question_clusters, pair_clusters = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    pairs = {}
    for r in gold:
        sid = r['sample_id']; a = before[sid] == r['semantic_answer']; b = after[sid] == r['semantic_answer']
        if b and not a: fixes.append(sid)
        if a and not b: harms.append(sid)
        c = question_clusters[r['source_group']]; c[0] += int(b) - int(a); c[1] += 1
        pairs[r['pair_id']] = r['source_group']
    matrix = {a: {b: 0 for b in STATES} for a in STATES}
    for p, source in pairs.items():
        matrix[old[p]][new[p]] += 1
        c = pair_clusters[source]; c[0] += int(new[p] == 'both_correct') - int(old[p] == 'both_correct'); c[1] += 1
    return dict(corrections=fixes, harms=harms, question_delta=(len(fixes)-len(harms))/len(gold) if gold else None, question_ci95=bootstrap(question_clusters), pair_delta=sum(v[0] for v in pair_clusters.values())/len(pairs) if pairs else None, pair_ci95=bootstrap(pair_clusters), pair_migration=matrix, interval_method='source_group paired bootstrap, 2000 draws, seed 20260920; exploratory')


def render(out, cases):
    """Reuse existing inline-thumbnail/static filtering pattern; no service needed."""
    cards = []; thumbnails = {}
    for c in cases:
        path = c['image_path']
        if path not in thumbnails:
            if sha(path) != c['image_sha256']: raise ValueError('image identity changed')
            with Image.open(path) as original:
                thumb = original.convert('RGB'); thumb.thumbnail((640, 480)); buffer = io.BytesIO(); thumb.save(buffer, format='JPEG', quality=75)
            thumbnails[path] = base64.b64encode(buffer.getvalue()).decode()
        tags = [c['cohort'], c['relation'], c['frame']]
        if c['i_g_changed']: tags.append('i_g_changed')
        if c['common_failure']: tags.append('common_failure')
        text = html.escape(json.dumps(c, ensure_ascii=False, indent=2))
        cards.append('<article data-tags="' + ' '.join(tags) + '"><h3>' + html.escape(c['sample_id']) + '</h3><img src="data:image/jpeg;base64,' + thumbnails[path] + '"><p>' + html.escape(c['question']) + '</p><p>gold=' + c['semantic_answer'] + '；' + ' / '.join(g + '=' + str(c['answers'][g]) for g in GROUPS) + '</p><details><summary>来源、四组raw与判分</summary><pre>' + text + '</pre></details></article>')
    options = ''.join('<option>' + t + '</option>' for t in ['all', 'i_g_changed', 'common_failure', 'same', 'opposite', 'body', 'screen', 'dev_old', 'dev_new'])
    page = '<!doctype html><meta charset="utf-8"><title>身份监督既有结果诊断</title><style>body{font-family:sans-serif;max-width:1000px;margin:auto}article{border:1px solid #ccc;padding:15px;margin:15px 0}img{max-width:100%;max-height:360px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>身份监督既有结果诊断</h1><p>200道开发题；已有辅助标签，evidence_verified=false。gold仅用于结果查看，无新模型推理或人工证据。</p><select id="filter">' + options + '</select><span id="count"></span>' + ''.join(cards) + '<script>const f=document.querySelector("#filter");function apply(){let n=0;document.querySelectorAll("article").forEach(x=>{let show=f.value==="all"||x.dataset.tags.split(" ").includes(f.value);x.hidden=!show;if(show)n++;});document.querySelector("#count").textContent="显示 "+n+" 题";}f.addEventListener("change",apply);apply();</script>'
    (out/'index.html').write_text(page)
    return dict(cards=len(cases), unique_images=len(thumbnails), all_images_sha_verified=True)


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    main_path = root/'data/annotations/assisted_reviewed_v3/pairs.jsonl'; reserve_path = main_path.with_name('reserve_pairs.jsonl')
    main, reserve = rows(main_path), rows(reserve_path)
    groups = label_groups(main, reserve)
    groups.update(created_utc=datetime.now(timezone.utc).isoformat(), input_sha256={str(p.relative_to(root)): sha(p) for p in (main_path, reserve_path)})
    write(out/'groups.json', groups)  # Persisted before any raw predictions are opened.
    frozen_group_sha = sha(out/'groups.json')
    gold = unique(main + reserve); selected = unique(groups['records'])
    train = [r for r in main if r['split'] == 'train']
    if {r['source_group'] for r in train} & {r['source_group'] for r in selected.values()}: raise ValueError('train/evaluation source overlap')
    base = root/'artifacts/identity_ablation_v1'; pred = {}; answers = {}; input_hashes = dict(groups['input_sha256'])
    for g in GROUPS:
        path = base/f'results/predictions_{g}.jsonl'; input_hashes[str(path.relative_to(root))] = sha(path)
        pred[g] = unique(rows(path))
        if set(pred[g]) != set(selected): raise ValueError('raw coverage mismatch')
        answers[g] = {s: parse(p['raw']['text']) for s, p in pred[g].items()}
        if any(answers[g][s] != p['semantic_answer'] for s, p in pred[g].items()): raise ValueError('cached parse differs')
    saved_path = base/'results/metrics.json'; saved = read(saved_path); input_hashes[str(saved_path.relative_to(root))] = sha(saved_path)
    metrics = {}; comparisons = {}; baselines = {}
    majority = {f: Counter(r['semantic_answer'] for r in train if r['frame'] == f).most_common(1)[0][0] for f in ('body', 'screen')}
    for name, ids in groups['subsets'].items():
        subset = [gold[s] for s in ids]
        metrics[name] = {g: score(subset, answers[g]) for g in GROUPS}
        comparisons[name] = {a+'__'+b: compare(subset, answers[a], answers[b]) for a, b in COMPARISONS}
        baselines[name] = {label: score(subset, {r['sample_id']: side if label != 'train_frame_majority' else majority[r['frame']] for r in subset}) for label, side in [('always_left', 'left'), ('always_right', 'right'), ('train_frame_majority', None)]}
        if name in saved['groups']:
            for g in GROUPS:
                for key in ('n', 'correct', 'pair_correct'):
                    expected = saved['groups'][name][g][key] if key != 'n' else saved['groups'][name][g]['n']
                    if metrics[name][g][key] != expected: raise ValueError('historical score mismatch')
            for key, c in comparisons[name].items():
                ref = saved['comparisons'][name][key]
                if len(c['corrections']) != ref['wrong_to_right'] or len(c['harms']) != ref['right_to_wrong']: raise ValueError('historical transitions mismatch')
                c.update(question_ci95=ref['net_change_ci95'], pair_ci95=ref['pairs']['net_change_ci95'], interval_method='reused verified historical source_group bootstrap, 2000, seed 20260920')
    assert [metrics['dev'][g]['correct'] for g in GROUPS] == [103, 142, 144, 144]
    assert [metrics['dev'][g]['pair_correct'] for g in GROUPS] == [26, 55, 53, 53]
    cases = []
    for sid in groups['subsets']['dev']:
        r = gold[sid]; p = pred['BASE'][sid]
        c = {**selected[sid], 'question': r['question'], 'image_path': p['image_path'], 'image_sha256': p['image_sha256'], 'label_origin': r['label_origin'], 'evidence_verified': r['evidence_verified'], 'human_review': r.get('human_review'), 'answers': {g: answers[g][sid] for g in GROUPS}, 'raw': {g: pred[g][sid]['raw']['text'] for g in GROUPS}}
        c['i_g_changed'] = answers['I'][sid] != answers['G'][sid]
        c['common_failure'] = all(answers[g][sid] != r['semantic_answer'] for g in ('A', 'G', 'I'))
        cases.append(c)
    training = dict(label_distribution={f: dict(n=sum(r['frame']==f for r in train), identity_equals_answer=sum(r['frame']==f and r['body_identity']==r['semantic_answer'] for r in train), answers=dict(Counter(r['semantic_answer'] for r in train if r['frame']==f)), identities=dict(Counter(r['body_identity'] for r in train if r['frame']==f))) for f in ('body','screen')}, train_frame_majority=majority, budgets={})
    for g in ('A','G','I'):
        path = base/f'training_{g}.json'; t = read(path); input_hashes[str(path.relative_to(root))] = sha(path)
        steps_path = base/f'results/training_steps_{g}.jsonl'; steps=rows(steps_path); input_hashes[str(steps_path.relative_to(root))]=sha(steps_path)
        for key in ('supervised_tokens','input_tokens','visual_tokens'):
            if sum(s[key] for s in steps)!=t[key]:raise ValueError('training budget mismatch')
        training['budgets'][g] = {k:t[k] for k in ('supervised_tokens','input_tokens','visual_tokens','micro_steps','optimizer_steps')}
    failures = {key: dict(n=sum(c[key] for c in cases), ids=[c['sample_id'] for c in cases if c[key]], breakdown={field: dict(Counter(c[field] for c in cases if c[key])) for field in ('relation','frame','semantic_answer','cohort')}) for key in ('i_g_changed','common_failure')}
    result = dict(metrics=metrics, comparisons=comparisons, baselines=baselines, training=training, failures=failures, evidence_verified=False, scope='post-hoc development diagnosis; no new inference or annotations')
    write(out/'metrics.json', result); write(out/'cases.json', cases)
    page = render(out, cases)
    if sha(out/'groups.json') != frozen_group_sha: raise ValueError('group definitions changed')
    manifest = dict(status='complete', host=socket.gethostname(), created_utc=datetime.now(timezone.utc).isoformat(), run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+socket.gethostname()+'_identity_diagnosis', code_base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(), generator_sha256=sha(__file__), inputs_sha256=input_hashes, outputs_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()}, strict_raw_reparsed=1224, labels_frozen_before_raw_read=True, page=page, evidence_verified=False, model_inference=False, gpu_used=False)
    write(out/'manifest.json', manifest)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=Path.cwd());parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.root.resolve(),args.out.resolve())
