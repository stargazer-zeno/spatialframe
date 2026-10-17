#!/usr/bin/env python
"""Independently audit paired-frame supervision, training records and raw answers.

Usage: python scripts/check_frame_pair.py --root CHECKOUT --out NEW_JSON
[--prepared-only]. Reads frozen labels, protocol and actual outputs without model
inference; writes explicit preparation-only or completed-experiment evidence.
"""
import argparse
import json
import random
from collections import Counter
import socket
from datetime import datetime, timezone
from pathlib import Path

from check_parallel_main import digest, read, rows, unique, score, transition

GROUPS = ('PAIR', 'REPEAT')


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


DUAL_HEADER = ('Answer both questions about the current image. Return only JSON with '
    'answer_1 and answer_2, each left, right or unknown, corresponding to Question 1 '
    'and Question 2 respectively. Do not use Markdown.\n')


def check_targets(gold, left, right, single_prompts):
    """Check actual question/answer mapping and exposure without the task builder."""
    pairs = {}
    for sid, row in gold.items():
        frames = pairs.setdefault(row['pair_id'], {})
        assert row['frame'] not in frames, 'duplicate pair frame'
        frames[row['frame']] = sid
    assert all(set(v) == {'body', 'screen'} for v in pairs.values())
    expected = {(pid, slot) for pid in pairs for slot in range(4)}
    assert len(left) == len(right) == len(expected), 'training coverage'
    seen = set(); exposures = {g:Counter() for g in GROUPS}
    positions = {g:Counter() for g in GROUPS}; changed_inputs = changed_targets = 0
    expected_order = sorted(expected)
    random.Random(20260920).shuffle(expected_order)
    assert [(r['pair_id'],r['slot']) for r in left] == expected_order, 'frozen training order'
    for a,b in zip(left,right):
        key = (a['pair_id'],a['slot']);pid,slot = key
        assert key in expected and key not in seen, 'duplicate/unknown training slot'
        seen.add(key)
        for field in ('sample_id','pair_id','slot','image','image_sha256','source_group','relation'):
            assert a[field] == b[field], 'group-dependent source'
        assert a['sample_id'] == pid
        body, screen = pairs[pid]['body'], pairs[pid]['screen']
        assert a['source_group'] == gold[body]['source_group'] == gold[screen]['source_group']
        assert a['relation'] == ('same' if gold[body]['semantic_answer'] == gold[screen]['semantic_answer'] else 'opposite')
        for group,record in zip(GROUPS,(a,b)):
            assert record['split'] == 'train' and record['view'] == 'original' and record['evidence_verified'] is False
            first = (body,screen)[slot if slot < 2 else slot-2]
            ids = [first] if slot < 2 else [first,(screen if first == body else body) if group == 'PAIR' else first]
            assert record['question_ids'] == ids, 'wrong question identity/order'
            answers = [gold[sid]['semantic_answer'] for sid in ids]
            assert record['question_answers'] == answers, 'incorrect answer metadata'
            target = dict(semantic_answer=answers[0]) if slot < 2 else dict(answer_1=answers[0],answer_2=answers[1])
            assert record['target'] == target and list(record['target']) == list(target), 'incorrect target or field order'
            prompt = single_prompts[first] if slot < 2 else DUAL_HEADER+'Question 1: '+gold[ids[0]]['question']+'\nQuestion 2: '+gold[ids[1]]['question']
            assert record['prompt'] == prompt, 'unexpected instruction or gold leakage'
            assert record['task'] == ('answer' if slot < 2 else 'dual')
            for index,sid in enumerate(ids):
                exposures[group][sid] += 1
                positions[group][sid,'single' if slot < 2 else index] += 1
        if slot < 2: assert a == b, 'single task changed'
        changed_inputs += a['prompt'] != b['prompt']
        changed_targets += a['target'] != b['target']
    assert seen == expected
    assert exposures['PAIR'] == exposures['REPEAT'] and set(exposures['PAIR'].values()) == {3}
    assert positions['PAIR'] == positions['REPEAT'] and set(positions['PAIR'].values()) == {1}
    opposite = sum(gold[v['body']]['semantic_answer'] != gold[v['screen']]['semantic_answer'] for v in pairs.values())
    assert changed_inputs == 2*len(pairs) and changed_targets == 2*opposite
    return dict(records=len(left),different_prompts=changed_inputs,different_targets=changed_targets,
                labels_per_question=3,answer_value_exposures=sum(exposures['PAIR'].values()),positions_matched=True)


def audit(root, prepared_only=False):
    base = root/'artifacts/frame_pair_v1'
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
    for name in ('matched_tokens', 'subsets', 'exposure'):
        assert digest(base/f'{name}.jsonl') == matching[f'{name}_sha256']
    subset_rows = unique(rows(base/'subsets.jsonl'))
    assert set(subset_rows) == set(relation)
    assert all(subset_rows[sid]['relation'] == value for sid,value in relation.items())
    train = {g: rows(base/f'train_{g}.jsonl') for g in GROUPS}
    historical_train = rows(root/'artifacts/identity_ablation_v1/train_A.jsonl')
    single_prompts = {r['sample_id']:r['prompt'] for r in historical_train}
    historical_by_id = {r['sample_id']:r for r in historical_train}
    for records in train.values():
        for record in records:
            expected = historical_by_id[record['question_ids'][0]]
            for field in ('image','image_sha256'):
                assert record[field] == expected[field], 'changed original image mapping'
    targets = check_targets(train_gold, train['PAIR'], train['REPEAT'],single_prompts)
    tokens = rows(base/'matched_tokens.jsonl')
    assert len(tokens) == 1280
    for index,item in enumerate(tokens):
        for group in GROUPS:
            record = train[group][index];counts=item['groups'][group]
            assert (item['pair_id'],item['slot'],item['task']) == (record['pair_id'],record['slot'],record['task'])
            for key in ('question_ids','question_answers'): assert counts[key] == record[key]
            assert counts['supervised_tokens'] == item['supervised_tokens'] > 0
            assert counts['input_tokens'] > 0 and counts['answer_tokens'] == len(record['question_ids'])
        assert item['groups']['PAIR']['visual_tokens'] == item['groups']['REPEAT']['visual_tokens']
    for group in GROUPS:
        for key in ('supervised_tokens','input_tokens','visual_tokens','answer_tokens'):
            assert sum(t['groups'][group][key] for t in tokens) == matching['totals'][group][key]
    exposure=unique(rows(base/'exposure.jsonl'))
    assert set(exposure) == set(train_gold)
    assert all({k:r[k] for k in ('total','single','answer_1','answer_2')} == dict(total=3,single=1,answer_1=1,answer_2=1) for r in exposure.values())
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
            for key in ('input_tokens','supervised_tokens','visual_tokens','answer_tokens','question_ids','question_answers'):
                assert step[key] == matched['groups'][group][key], (group,i,key)
            assert step['pair_id'] == record['pair_id']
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
    for key in ('supervised_tokens','visual_tokens'):
        assert training['PAIR'][key] == training['REPEAT'][key]
    for sid in inputs:
        for key in ('input_tokens','visual_tokens'):
            assert predictions['PAIR'][sid]['raw'][key] == predictions['REPEAT'][sid]['raw'][key]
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
        changes = transition(gold,outcomes['REPEAT'],outcomes['PAIR'])
        comparison = saved['comparisons'][split]['REPEAT__PAIR']
        for frame, counts in changes.items():
            ref = comparison if frame == 'all' else comparison['frames'][frame]
            assert counts['corrections'] == ref['wrong_to_right']
            assert counts['harms'] == ref['right_to_wrong']
            items = [(row['source_group'],int(outcomes['PAIR'][sid])-int(outcomes['REPEAT'][sid]))
                     for sid,row in gold.items() if frame == 'all' or row['frame'] == frame]
            assert cluster_interval(items) == ref['net_change_ci95']
        pairs = {}
        for sid, truth in gold.items():
            pairs.setdefault(truth['pair_id'], []).append(sid)
        before = {pid:all(outcomes['REPEAT'][sid] for sid in ids) for pid,ids in pairs.items()}
        after = {pid:all(outcomes['PAIR'][sid] for sid in ids) for pid,ids in pairs.items()}
        assert sum(not before[p] and after[p] for p in pairs) == comparison['pairs']['wrong_to_right']
        assert sum(before[p] and not after[p] for p in pairs) == comparison['pairs']['right_to_wrong']
        assert cluster_interval((gold[ids[0]]['source_group'],int(after[pid])-int(before[pid]))
                                for pid,ids in pairs.items()) == comparison['pairs']['net_change_ci95']
        for group, values in [('REPEAT', before), ('PAIR', after)]:
            assert cluster_interval((gold[ids[0]]['source_group'],int(values[pid]))
                                    for pid,ids in pairs.items()) == saved['groups'][split][group]['pair_ci95']
        scores[split]['REPEAT__PAIR'] = changes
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
