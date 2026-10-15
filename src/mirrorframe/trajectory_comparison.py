"""Compare audited initial, trajectory-SFT and additional-SFT dev outcomes.

Usage: python -m mirrorframe.trajectory_comparison. Reads all three complete,
audited checkpoints and calibration-frozen selections; writes comparison.json.
No new inference, dev selection, answer repair or independent-evidence claim.
"""
import json
from collections import defaultdict
from .io import read_jsonl, sha256, write_json
from .input_search import gold_rows
from .trajectory_evaluation import ROOT, GROUPS, VARIANTS, parsed_record, verify
from .paired_report import transitions
from .overlay_report import pair_transition


def compare(gold, before, after):
    """Compare strict raw answers with exact coverage; preserve raw records."""
    expected = {r['sample_id'] for r in gold}
    pairs = defaultdict(list)
    for row in gold: pairs[row['pair_id']].append(row)
    if not gold or len(expected) != len(gold) or any(len(rows) != 2 or {r['frame'] for r in rows} != {'body', 'screen'} or len({r['source_group'] for r in rows}) != 1 for rows in pairs.values()):
        raise ValueError('invalid complete gold pairs')
    details = []
    for rows in (before, after):
        indexed = {r['sample_id']:r for r in rows}
        if len(rows) != len(expected) or set(indexed) != expected:
            raise ValueError('comparison coverage mismatch')
        details.append([dict(sample_id=r['sample_id'],
            correct=int(parsed_record(indexed[r['sample_id']])[0] == r['semantic_answer'])) for r in gold])
    a, b = details
    result = dict(**transitions(gold, a, b), pairs=pair_transition(gold, a, b))
    result['classes'] = {}
    for frame in ('body', 'screen'):
        for side in ('left', 'right'):
            subset = [r for r in gold if r['frame'] == frame and r['semantic_answer'] == side]
            if subset:
                result['classes'][frame+'_'+side] = dict(n=len(subset), **transitions(subset, a, b))
    result['frames'] = {f: transitions([r for r in gold if r['frame'] == f], a, b) for f in ('body', 'screen')}
    result['correct_before'] = sum(r['correct'] for r in a)
    result['correct_after'] = sum(r['correct'] for r in b)
    return result


def load_audited(variant, expected):
    folder = ROOT/('results_'+variant+'_dev')
    audit = json.loads((folder/'audit.json').read_text())
    report = json.loads((folder/'metrics.json').read_text())
    selection = json.loads((ROOT/('selection_'+variant+'.json')).read_text())
    if audit['status'] != 'passed' or sha256(folder/'metrics.json') != audit['metrics_sha256']:
        raise ValueError('audited metrics changed')
    if report['variant'] != variant or report['split'] != 'dev' or report['fixed_selection'] != selection:
        raise ValueError('checkpoint/split/selection mismatch')
    if selection['fixed_winner'] not in ('ST', 'FIXED'):
        raise ValueError('invalid fixed selection')
    records = {}
    for group in GROUPS:
        file = folder/(group+'.jsonl')
        if sha256(file) != audit['raw_sha256'][group]: raise ValueError('audited raw changed')
        rows = read_jsonl(file)
        if len(rows) != len(expected) or {r['sample_id'] for r in rows} != expected:
            raise ValueError('dev coverage mismatch')
        for row in rows:
            if row['group'] != group: raise ValueError('raw condition mismatch')
            parsed_record(row)
        records[group] = rows
    return records, report, selection, dict(metrics_sha256=audit['metrics_sha256'],
        raw_sha256=audit['raw_sha256'], audit_sha256=sha256(folder/'audit.json'),
        selection_sha256=sha256(ROOT/('selection_'+variant+'.json')))


def build():
    verify()
    gold = gold_rows('dev'); expected = {r['sample_id'] for r in gold}
    records = {}; reports = {}; selections = {}; evidence = {}
    for variant in VARIANTS:
        records[variant], reports[variant], selections[variant], evidence[variant] = load_audited(variant, expected)
    # All comparisons are specified independently of observed dev performance.
    comparisons = [(('initial', g), (v, g)) for v in ('policy', 'control') for g in GROUPS]
    comparisons += [(('control', g), ('policy', g)) for g in GROUPS]
    comparisons += [((v, g), ('policy', 'DYNAMIC')) for v, g in
                    [('initial','C0'), ('control','C0'),
                     ('initial',selections['initial']['fixed_winner']),
                     ('control',selections['control']['fixed_winner']),
                     ('policy',selections['policy']['fixed_winner'])]]
    result = dict(evidence=evidence, evidence_verified=False,
        scope='Same-corpus assisted development; comparisons do not select new models or prompts. Additional SFT matches optimizer steps, not measured compute. Recorded component costs are not online latency.',
        fixed_selections={v: s['fixed_winner'] for v,s in selections.items()}, subsets={})
    for split in ('all', 'dev_old', 'dev_new'):
        truth = gold if split == 'all' else gold_rows(split)
        wanted = {r['sample_id'] for r in truth}; output = {}
        for before, after in comparisons:
            name = ':'.join(before)+'__'+':'.join(after)
            a = [r for r in records[before[0]][before[1]] if r['sample_id'] in wanted]
            b = [r for r in records[after[0]][after[1]] if r['sample_id'] in wanted]
            output[name] = compare(truth, a, b)
        result['subsets'][split] = dict(comparisons=output,
            costs={v:{g:dict(pipeline=reports[v][split]['groups'][g]['pipeline_cost'], model=reports[v][split]['groups'][g]['cost']) for g in GROUPS} for v in VARIANTS})
    path = ROOT/'comparison.json'
    if path.exists(): raise FileExistsError('preserve existing comparison')
    write_json(path, result); print(path)


if __name__ == '__main__': build()
