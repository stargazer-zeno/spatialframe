#!/usr/bin/env python
"""Independently audit matched supervision, training records and raw answers.

Usage: python scripts/check_identity_match.py --root CHECKOUT --out NEW_JSON
[--prepared-only]. Reads frozen labels, protocol and actual outputs without model
inference; writes explicit preparation-only or completed-experiment evidence.
"""
import argparse
import json
import random
import socket
from datetime import datetime, timezone
from pathlib import Path

from check_parallel_main import digest, read, rows, unique, score, transition

GROUPS = ('M_ID', 'M_REP')


def cluster_interval(items):
    """Resample source totals and sizes, retaining within-source dependence."""
    clusters = {}
    for source, value in items:
        total, size = clusters.get(source, (0, 0))
        clusters[source] = (total + value, size + 1)
    values = list(clusters.values())
    assert values, 'empty bootstrap population'
    rng = random.Random(20260920)
    estimates = []
    for _ in range(2000):
        total = size = 0
        for _ in values:
            value, count = values[rng.randrange(len(values))]
            total += value
            size += count
        estimates.append(total / size)
    estimates.sort()
    return [estimates[50], estimates[1950]]


def check_targets(gold, left, right):
    """Reject extra/missing slots, input changes and non-auxiliary target changes."""
    expected = {(sid, slot) for sid in gold for slot in (0, 1)}
    assert len(left) == len(right) == len(expected), 'training coverage'
    seen = set()
    different = 0
    for a, b in zip(left, right):
        key = (a['sample_id'], a['slot'])
        assert key in expected and key not in seen, 'duplicate/unknown training slot'
        seen.add(key)
        assert {k:v for k,v in a.items() if k != 'target'} == {
            k:v for k,v in b.items() if k != 'target'}, 'group-dependent input'
        truth = gold[key[0]]
        assert a['split'] == 'train' and a['view'] == 'original'
        assert a['source_group'] == truth['source_group']
        assert a['evidence_verified'] is False
        for group, record in zip(GROUPS, (a, b)):
            target = {'semantic_answer': truth['semantic_answer']}
            assert record['task'] == ('answer' if key[1] == 0 else 'state')
            if key[1] == 1:
                target['state'] = {k:truth[k] for k in ('frame', 'target_box', 'owner_box')}
                target['state']['auxiliary_side'] = truth[
                    'body_identity' if group == 'M_ID' else 'semantic_answer']
            assert record['target'] == target, 'incorrect or additional target fields'
        different += a['target'] != b['target']
    assert seen == expected
    return {'records': len(left), 'different_targets': different,
            'expected_different_targets': sum(t['body_identity'] != t['semantic_answer'] for t in gold.values())}


def audit(root, prepared_only=False):
    base = root/'artifacts/identity_match_v1'
    protocol = read(base/'protocol.json')
    main = rows(root/'data/annotations/assisted_reviewed_v3/pairs.jsonl')
    reserve = rows(root/'data/annotations/assisted_reviewed_v3/reserve_pairs.jsonl')
    train_gold = unique([r for r in main if r['split'] == 'train'])
    partitions = {'calibration': unique([r for r in reserve if r['split'] == 'train']),
                  'dev': unique([r for r in main+reserve if r['split'] == 'dev'])}
    assert len(train_gold) == 640 and [len(v) for v in partitions.values()] == [106, 200]
    source_sets = [{r['source_group'] for r in data.values()} for data in [train_gold, *partitions.values()]]
    assert all(not a & b for i,a in enumerate(source_sets) for b in source_sets[i+1:])
    partitions['dev_old'] = unique([r for r in main if r['split'] == 'dev'])
    partitions['dev_new'] = unique([r for r in reserve if r['split'] == 'dev'])
    screens = {r['pair_id']:r for r in main+reserve if r['frame'] == 'screen'}
    relation = {r['sample_id']:('same' if r['body_identity'] == screens[r['pair_id']]['semantic_answer']
                              else 'opposite') for r in main+reserve}
    for split, subset in list(partitions.items()):
        for kind in ('same','opposite'):
            partitions[split+'_'+kind] = {sid:r for sid,r in subset.items() if relation[sid] == kind}
    for filename, sha in protocol['source_sha256'].items():
        assert digest(root/'src/mirrorframe'/filename) == sha, filename
    for filename, sha in protocol['data_sha256'].items():
        assert digest(root/filename) == sha, filename
    for group, sha in protocol['train_sha256'].items():
        assert digest(base/f'train_{group}.jsonl') == sha
    assert digest(base/'eval_inputs.jsonl') == protocol['eval_sha256']
    assert digest(base/'matching.json') == protocol['matching_sha256']
    matching = read(base/'matching.json')
    for name in ('matched_tokens', 'subsets'):
        assert digest(base/f'{name}.jsonl') == matching[f'{name}_sha256']
    subset_rows = unique(rows(base/'subsets.jsonl'))
    assert set(subset_rows) == set(relation)
    assert all(subset_rows[sid]['relation'] == value for sid,value in relation.items())
    train = {g: rows(base/f'train_{g}.jsonl') for g in GROUPS}
    targets = check_targets(train_gold, train['M_ID'], train['M_REP'])
    assert targets['different_targets'] == targets['expected_different_targets'] == matching['different_targets']
    tokens = rows(base/'matched_tokens.jsonl')
    assert len(tokens) == 1280
    for item, record in zip(tokens, train['M_ID']):
        assert (item['sample_id'], item['slot'], item['task']) == (record['sample_id'], record['slot'], record['task'])
        assert item['supervised_tokens'] > 0 and item['input_tokens'] > 0
    for key in ('supervised_tokens', 'input_tokens', 'auxiliary_tokens'):
        assert sum(t[key] for t in tokens) == matching[key]
    inputs = unique(rows(base/'eval_inputs.jsonl'))
    assert set(inputs) == set(partitions['calibration']) | set(partitions['dev'])
    historical_inputs = unique(rows(root/'artifacts/identity_ablation_v1/eval_inputs.jsonl'))
    assert inputs == historical_inputs, 'changed C0 evaluation identity'
    assert protocol['seed'] == 20260920 and protocol['max_pixels'] == 262144 and protocol['max_new_tokens'] == 256
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
                  evidence_verified=False, protocol_sha256=digest(base/'protocol.json'),
                  targets=targets, matching=matching, completed_experiment=False,
                  status='preparation_verified')
    if prepared_only:
        return result
    saved = read(base/'results/metrics.json')
    predictions = {}; training = {}; raw_hashes = {}; initial = set()
    for group in GROUPS:
        tr = read(base/f'training_{group}.json')
        run = root/tr['path']
        assert tr['status'] == 'training_complete'
        assert tr['micro_steps'] == 1280 and tr['optimizer_steps'] == 160
        init = read(run/'initialization.json')
        assert init['initialized_from_adapter'] is False
        assert init['base'] == protocol['model'] and init['seed'] == protocol['seed']
        assert init['base_revision'] == protocol['model_download']['resolved_revision']
        assert init['initial_trainable_sha256'] == tr['initial_trainable_sha256']
        initial.add(tr['initial_trainable_sha256'])
        assert tr['initial_trainable_sha256'] != tr['final_trainable_sha256']
        steps = rows(run/'steps.jsonl'); assert len(steps) == 1280
        updates = []
        for i,(step,record,matched) in enumerate(zip(steps, train[group], tokens),1):
            assert step['micro_step'] == i and step['optimizer_step'] == i//8
            assert (step['sample_id'],step['slot']) == (record['sample_id'],record['slot'])
            assert step['optimizer_stepped'] == (i % 8 == 0)
            for key in ('input_tokens','supervised_tokens','auxiliary_tokens'):
                assert step[key] == matched[key], (group,i,key)
            if step['optimizer_stepped']:
                expected = 1e-4 * min((i//8)/8, max(0,(160-i//8)/152))
                assert abs(step['learning_rate']-expected) < 1e-12
                updates.append(step['learning_rate'])
        assert len(updates) == 160 and sum(v > 0 for v in updates) == 159
        for key in ('supervised_tokens','input_tokens','visual_tokens'):
            assert sum(s[key] for s in steps) == tr[key]
        for filename, sha in tr['adapter_sha256'].items(): assert digest(run/filename) == sha
        config = read(run/'config.json')
        assert config['protocol_sha256'] == digest(base/'protocol.json') and config['smoke'] is False
        assert read(run/'gpu.json')['uuid'] == protocol['gpu_uuid']
        for filename, sha in config['provenance']['source_sha256'].items():
            assert digest(run/'source_snapshot'/filename) == sha
        evaluation = read(base/f'evaluation_{group}.json')
        assert evaluation['status'] == 'complete' and evaluation['records'] == 306
        eval_run = root/evaluation['path']
        cfg = read(eval_run/'config.json')
        assert cfg['training'] == tr and cfg['protocol_sha256'] == digest(base/'protocol.json')
        assert read(eval_run/'gpu.json')['uuid'] == protocol['gpu_uuid']
        for filename, sha in cfg['provenance']['source_sha256'].items():
            assert digest(eval_run/'source_snapshot'/filename) == sha
        rawpath = base/f'results/predictions_{group}.jsonl'
        assert digest(rawpath) == evaluation['raw_sha256'] == digest(eval_run/'predictions.jsonl')
        predictions[group] = unique(rows(rawpath))
        assert set(predictions[group]) == set(inputs)
        for sid,pred in predictions[group].items():
            item = inputs[sid]
            assert pred['model_input'] == dict(question=item['question'],observations={})
            for key in ('image_sha256','prompt_sha256'): assert pred[key] == item[key]
            assert 0 <= pred['raw']['generated_tokens'] <= protocol['max_new_tokens']
        training[group] = {**tr, 'actual_nonzero_lr_updates': sum(v > 0 for v in updates)}
        raw_hashes[str(rawpath)] = digest(rawpath)
    assert len(initial) == 1 and len({v['final_trainable_sha256'] for v in training.values()}) == 2
    for key in ('supervised_tokens','input_tokens','visual_tokens'):
        assert training['M_ID'][key] == training['M_REP'][key]
    for sid in inputs:
        for key in ('input_tokens','visual_tokens'):
            assert predictions['M_ID'][sid]['raw'][key] == predictions['M_REP'][sid]['raw'][key]
    scores = {}
    for split,gold in partitions.items():
        scores[split] = {}; outcomes = {}
        for group in GROUPS:
            scored, correct = score(gold, {sid:predictions[group][sid] for sid in gold})
            reference = saved['groups'][split][group]
            assert scored['correct']['all'] == reference['correct']
            assert scored['pair_correct'] == reference['pair_correct']
            assert scored['denominators']['all'] == reference['n']
            assert scored['pairs'] == reference['pair_n']
            assert reference['bootstrap_unit'] == 'source_group'
            assert reference['bootstrap_iterations'] == 2000 and reference['bootstrap_seed'] == 20260920
            assert cluster_interval((row['source_group'],int(correct[sid])) for sid,row in gold.items()) == reference['accuracy_ci95']
            assert scored['prediction_distribution'] == reference['prediction_distribution']
            for frame in ('body', 'screen'):
                assert scored['denominators'][frame] == reference['frames'][frame]['n']
                assert scored['correct'][frame] / scored['denominators'][frame] == reference['frames'][frame]['accuracy']
                for side in ('left', 'right'):
                    key = frame + '_' + side
                    n = scored['denominators'].get(key, 0)
                    k = scored['correct'].get(key, 0)
                    assert reference['side_recall'][frame][side] == dict(n=n, correct=k, recall=k/n if n else None)
            scores[split][group] = scored; outcomes[group] = correct
        changes = transition(gold,outcomes['M_REP'],outcomes['M_ID'])
        comparison = saved['comparisons'][split]['M_REP__M_ID']
        for frame, counts in changes.items():
            ref = comparison if frame == 'all' else comparison['frames'][frame]
            assert counts['corrections'] == ref['wrong_to_right']
            assert counts['harms'] == ref['right_to_wrong']
            items = [(row['source_group'],int(outcomes['M_ID'][sid])-int(outcomes['M_REP'][sid]))
                     for sid,row in gold.items() if frame == 'all' or row['frame'] == frame]
            assert cluster_interval(items) == ref['net_change_ci95']
        pairs = {}
        for sid, truth in gold.items():
            pairs.setdefault(truth['pair_id'], []).append(sid)
        before = {pid:all(outcomes['M_REP'][sid] for sid in ids) for pid,ids in pairs.items()}
        after = {pid:all(outcomes['M_ID'][sid] for sid in ids) for pid,ids in pairs.items()}
        assert sum(not before[p] and after[p] for p in pairs) == comparison['pairs']['wrong_to_right']
        assert sum(before[p] and not after[p] for p in pairs) == comparison['pairs']['right_to_wrong']
        assert cluster_interval((gold[ids[0]]['source_group'],int(after[pid])-int(before[pid]))
                                for pid,ids in pairs.items()) == comparison['pairs']['net_change_ci95']
        for group, values in [('M_REP', before), ('M_ID', after)]:
            assert cluster_interval((gold[ids[0]]['source_group'],int(values[pid]))
                                    for pid,ids in pairs.items()) == saved['groups'][split][group]['pair_ci95']
        scores[split]['M_REP__M_ID'] = changes
    result.update(status='completed_experiment_verified', completed_experiment=True,
                  scores=scores, training=training, raw_sha256=raw_hashes, raw_records=612)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--prepared-only',action='store_true')
    args = parser.parse_args()
    result = audit(args.root,args.prepared_only)
    with args.out.open('x') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2); stream.write('\n')
    print(result['status'],args.out)
