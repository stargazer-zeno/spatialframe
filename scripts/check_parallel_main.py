#!/usr/bin/env python
"""Independently audit the two completed development experiments without inference.

Usage: python scripts/check_parallel_main.py --tool-root PATH --identity-root PATH
--out NEW_JSON. Reads accepted labels, frozen protocols and raw outputs; writes
integer scores, transitions, training identity checks and compact file hashes.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import socket
from datetime import datetime, timezone


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def unique(records):
    result = {r['sample_id']: r for r in records}
    assert len(result) == len(records), 'duplicate IDs'
    return result


class ObjectPairs(list):
    """Distinguish JSON objects from arrays while retaining duplicate keys."""


def answer(record):
    try:
        value = json.loads(record['raw']['text'], object_pairs_hook=ObjectPairs)
        if (isinstance(value, ObjectPairs) and len(value) == 1
                and value[0][0] == 'semantic_answer'
                and value[0][1] in ('left', 'right', 'unknown')):
            return value[0][1]
    except (ValueError, TypeError, IndexError):
        pass
    return None


def score(gold, pred):
    assert set(gold) == set(pred), 'coverage mismatch'
    counts = Counter(); denominators = Counter(); pairs = defaultdict(list)
    distribution = defaultdict(Counter); correct = {}
    for sid, truth in gold.items():
        a = answer(pred[sid]); assert a == pred[sid]['semantic_answer']
        ok = a == truth['semantic_answer']; correct[sid] = ok
        for key in ('all', truth['frame'], truth['frame'] + '_' + truth['semantic_answer']):
            counts[key] += ok; denominators[key] += 1
        pairs[truth['pair_id']].append((truth['frame'], ok))
        distribution[truth['frame']][str(a)] += 1
    assert all(len(v) == 2 and {x[0] for x in v} == {'body', 'screen'} for v in pairs.values())
    return dict(correct=dict(counts), denominators=dict(denominators),
                pair_correct=sum(all(x[1] for x in v) for v in pairs.values()), pairs=len(pairs),
                prediction_distribution={k: dict(v) for k, v in distribution.items()}), correct


def transition(gold, before, after):
    return {frame: dict(corrections=sum(not before[s] and after[s] for s,t in gold.items() if frame == 'all' or t['frame'] == frame),
                        harms=sum(before[s] and not after[s] for s,t in gold.items() if frame == 'all' or t['frame'] == frame))
            for frame in ('all', 'body', 'screen')}


def audit(tool_root, identity_root):
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(), evidence_verified=False)
    hashes = {}; experiments = {}
    for name, root, groups in [('tool', tool_root, ['C0','OLD_CT','NEW_CT']), ('identity', identity_root, ['BASE','A','G','I'])]:
        base = root/'artifacts'/('tool_main_v1' if name == 'tool' else 'identity_ablation_v1')
        main = rows(root/'data/annotations/assisted_reviewed_v3/pairs.jsonl')
        reserve = rows(root/'data/annotations/assisted_reviewed_v3/reserve_pairs.jsonl')
        sets = dict(calibration=unique([r for r in reserve if r['split']=='train']),
                    dev=unique([r for r in main+reserve if r['split']=='dev']))
        saved = read(base/('metrics.json' if name=='tool' else 'results/metrics.json'))
        experiment = {}; predictions = {}
        for split, gold in sets.items():
            experiment[split] = {}; outcomes = {}
            for g in groups:
                path = base/(f'{split}_{g}.jsonl' if name=='tool' else f'results/predictions_{g}.jsonl')
                raw = unique(rows(path)); predictions[g] = raw if name=='identity' else {**predictions.get(g, {}), **raw}
                pred = {sid:p for sid,p in raw.items() if sid in gold}
                if name=='tool': assert len(pred)==len(raw)
                metrics, correct = score(gold, pred); outcomes[g] = correct
                reference = saved[split]['metrics'][g] if name=='tool' else saved['groups'][split][g]
                assert metrics['pair_correct'] == reference['pair_correct']
                assert metrics['correct']['all'] == (reference['correct']['all'] if name=='tool' else reference['correct'])
                if name=='tool': assert metrics['correct']==reference['correct']
                else:
                    for frame in ('body','screen'):
                        for side in ('left','right'):
                            ref=reference['side_recall'][frame][side]
                            assert ref['correct']==metrics['correct'][frame+'_'+side]
                            assert ref['n']==metrics['denominators'][frame+'_'+side]
                experiment[split][g] = metrics
                hashes[str(path)] = digest(path)
            comparisons = [('C0','NEW_CT'),('OLD_CT','NEW_CT')] if name=='tool' else [('BASE','A'),('A','G'),('G','I')]
            experiment[split]['transitions'] = {a+'__'+b:transition(gold,outcomes[a],outcomes[b]) for a,b in comparisons}
        if name=='tool':
            protocol=read(base/'protocol.json')
            for filename,sha in protocol['source_sha256'].items():
                assert digest(root/'src/mirrorframe'/filename)==sha
            assert digest(base/'inputs.json')==protocol['inputs_sha256']
            for filename,sha in protocol['adapter_sha256'].items():
                assert digest(Path(protocol['training_run'])/filename)==sha
            for entry in ('tools_execution.json','inference_execution.json'):
                execution=read(base/entry);assert execution['status']=='complete'
                run=Path(execution['path']);run=run if run.is_absolute() else root/run
                config=read(run/'config.json');assert config['protocol_sha256']==digest(base/'protocol.json')
                for filename,sha in config['provenance']['source_sha256'].items():
                    assert digest(run/'source_snapshot'/filename)==sha
            toolrows=rows(base/'tools.jsonl');assert len(toolrows)==306
            fallback=0
            for t in toolrows:
                assert digest(t['view_path'])==t['view_sha256']
                if t['status']=='ok':continue
                fallback+=1;sid=t['sample_id'];a=predictions['C0'][sid];b=predictions['NEW_CT'][sid]
                assert t['observations']=={}
                assert a['image_sha256']==b['image_sha256']==t['view_sha256']
                assert a['prompt_sha256']==b['prompt_sha256'] and a['raw']['text']==b['raw']['text']
            assert fallback==108
            experiment['fallback_exact']=fallback
            experiment['protocol_sha256']=digest(base/'protocol.json')
            experiment['adapter_sha256']=protocol['adapter_sha256']
        if name=='identity':
            protocol=read(base/'protocol.json'); training={}; initial=set(); order=None
            for filename,sha in protocol['source_sha256'].items():
                assert digest(root/'src/mirrorframe'/filename)==sha
            for filename,sha in protocol['data_sha256'].items(): assert digest(root/filename)==sha
            for g,sha in protocol['train_sha256'].items(): assert digest(base/f'train_{g}.jsonl')==sha
            assert digest(base/'eval_inputs.jsonl')==protocol['eval_sha256']
            inputs=unique(rows(base/'eval_inputs.jsonl'))
            for g in groups:
                index=read(base/f'evaluation_{g}.json'); run=root/index['path']
                assert index['status']=='complete' and index['records']==306
                assert read(run/'status.json')==dict(status='complete',records=306)
                assert digest(run/'predictions.jsonl')==index['raw_sha256']==digest(base/f'results/predictions_{g}.jsonl')
                cfg=read(run/'config.json');assert cfg['protocol_sha256']==digest(base/'protocol.json')
                assert set(predictions[g])==set(inputs)
                for sid,p in predictions[g].items():
                    item=inputs[sid]
                    assert p['model_input']==dict(question=item['question'],observations={})
                    for key in ('image_sha256','prompt_sha256'): assert p[key]==item[key]
                    for key in ('input_tokens','visual_tokens'): assert p['raw'][key]==predictions['BASE'][sid]['raw'][key]
                if g=='BASE': assert cfg['training'] is None; continue
                tr=read(base/f'training_{g}.json');run=root/tr['path'];steps=rows(run/'steps.jsonl')
                assert cfg['training']==tr
                assert tr['status']=='training_complete' and tr['micro_steps']==1280 and tr['optimizer_steps']==160
                assert len(steps)==1280
                actual=[(s['sample_id'],s['slot']) for s in steps]
                expected=[(s['sample_id'],s['slot']) for s in rows(base/f'train_{g}.jsonl')]
                assert actual==expected and (order is None or order==actual);order=actual
                assert [s['micro_step'] for s in steps]==list(range(1,1281))
                assert all(s['optimizer_step']==s['micro_step']//8 for s in steps)
                for key in ('supervised_tokens','input_tokens','visual_tokens'): assert sum(s[key] for s in steps)==tr[key]
                assert tr['initial_trainable_sha256']!=tr['final_trainable_sha256'];initial.add(tr['initial_trainable_sha256'])
                for file,sha in tr['adapter_sha256'].items(): assert digest(run/file)==sha
                training[g]={k:tr[k] for k in ('path','seconds','micro_steps','optimizer_steps','supervised_tokens','input_tokens','visual_tokens','initial_trainable_sha256','final_trainable_sha256','adapter_sha256')}
                training[g]['nonzero_lr_updates']=sum(min(s/8,max(0,(160-s)/152))>0 for s in range(1,161))
            assert len(initial)==1
            assert len({t['final_trainable_sha256'] for t in training.values()})==3
            experiment['training']=training;experiment['protocol_sha256']=digest(base/'protocol.json')
        experiments[name]=experiment
    result.update(experiments=experiments,raw_sha256=hashes,status='passed')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool-root',type=Path,required=True)
    parser.add_argument('--identity-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); result=audit(args.tool_root,args.identity_root)
    with args.out.open('x') as f: json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print('Independent raw scores, transitions and training identities passed:',args.out)
