"""Independently count finite-search results and verify their frozen selection.

Usage: python scripts/check_input_search.py calibration|dev.
Reads raw predictions and generated metrics; writes integer/recall checks without
rerunning tools or inference, changing labels, or treating state as verified truth.
"""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path

from mirrorframe.input_search import ROOT,gold_rows,verify
from mirrorframe.input_variants import parse
from mirrorframe.input_search_report import verify_selection
from mirrorframe.io import read_jsonl,write_json,sha256


def check(split):
    protocol=verify();root=ROOT/(split+'_results');metrics=json.loads((root/'metrics.json').read_text());index=json.loads((root/'run_index.json').read_text())
    all_rows={g:read_jsonl(root/(g+'.jsonl')) for g in index['raw_sha256']}
    for group,digest in index['raw_sha256'].items():
        if sha256(root/(group+'.jsonl'))!=digest:raise ValueError('raw hash changed')
    result={};visual_by_hash=defaultdict(set)
    for part,scores in metrics.items():
        gold={r['sample_id']:r for r in gold_rows(part)};part_result={};correctness={}
        for group,raw_rows in all_rows.items():
            rows=[r for r in raw_rows if r['sample_id'] in gold]
            if len(rows)!=len(gold) or {r['sample_id'] for r in rows}!=set(gold):raise ValueError('missing/duplicate IDs')
            correct={};frames=Counter();pairs=defaultdict(list);truth_counts=Counter();class_correct=Counter();formats=0
            for row in rows:
                answer,reason=parse(row['raw']['text'],group)
                if (answer,reason)!=(row['semantic_answer'],row['reason']):raise ValueError('cached interpretation changed')
                truth=gold[row['sample_id']];value=int(answer==truth['semantic_answer']);correct[row['sample_id']]=value
                frames[truth['frame']]+=value;pairs[truth['pair_id']].append(value);formats+=int(reason is not None)
                key=(truth['frame'],truth['semantic_answer']);truth_counts[key]+=1;class_correct[key]+=value
                visual_by_hash[row['image_sha256']].add(row['raw']['visual_tokens'])
            total=sum(correct.values());pair_correct=sum(len(v)==2 and all(v) for v in pairs.values());m=scores['groups'][group]
            if m['n']!=len(gold) or not math.isclose(m['accuracy'],total/len(gold)) or not math.isclose(m['pair_accuracy'],pair_correct/len(pairs)):raise ValueError('main score mismatch')
            for frame in ('body','screen'):
                n=sum(r['frame']==frame for r in gold.values())
                if not math.isclose(m['frames'][frame]['accuracy'],frames[frame]/n):raise ValueError('frame score mismatch')
                for side in ('left','right'):
                    if not math.isclose(scores['classes'][group][frame]['recall'][side],class_correct[(frame,side)]/truth_counts[(frame,side)]):raise ValueError('class recall mismatch')
            part_result[group]=dict(correct=total,pairs=pair_correct,frames=dict(frames),format_failures=formats);correctness[group]=correct
        for comparison,counts in scores['comparisons'].items():
            before,after=comparison.split('__');a=correctness[before];b=correctness[after]
            fix=sum(not a[s] and b[s] for s in gold);harm=sum(a[s] and not b[s] for s in gold)
            if (fix,harm)!=(counts['wrong_to_right'],counts['right_to_wrong']):raise ValueError('transition mismatch')
        result[part]=part_result
    if any(len(v)!=1 for v in visual_by_hash.values()):raise ValueError('same-image visual budget differs')
    selection=verify_selection(protocol) if split=='dev' else None
    write_json(ROOT/(split+'_verification.json'),dict(counts=result,raw_hashes_verified=index['raw_sha256'],same_image_visual_tokens_equal=True,
        selection_recomputed=selection is not None,evidence_verified=False,scope='Independent integer/class/transition checks; intervals use existing source-group bootstrap.'))
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('split',choices=['calibration','dev']);check(parser.parse_args().split)
