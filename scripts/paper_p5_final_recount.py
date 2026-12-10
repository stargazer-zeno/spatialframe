"""Independently recompute P5 accuracies, cluster membership and paired transitions.

Usage: REPORT. Uses the exported question outcomes and sealed group proposal,
and verifies the main metrics without importing the primary grading function.
"""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

from mirrorframe.io import sha256
from paper_p5_final_run import PUBLIC
from paper_p5_sources import load, store


def recount(report):
    metrics = load(report/'metrics.json')
    path = report/'questions.jsonl.gz'
    assert sha256(path)==metrics['questions']
    group = {r['key']:r['proposed_cluster'] for r in load(PUBLIC/'metadata_group_proposal.json')}
    grouped = defaultdict(list)
    with gzip.open(path,'rt') as stream:
        for line in stream:
            row = json.loads(line)
            assert row['group']==group[row['pair']]
            grouped[row['size'],row['frame']].append(row)
    assert len(grouped)==4 and all(len({r['id'] for r in rows})==len(rows)==312 for rows in grouped.values())
    checked = 0
    for (size,frame),rows in grouped.items():
        section = metrics['results'][size][frame]
        for name,entry in section['arms'].items():
            for metric,test in [('vanilla',lambda p,y:p[0]==y),('circular',lambda p,y:all(v==y for v in p))]:
                counts=[]
                for seed in metrics['seeds']:
                    counts.append(sum(test(r['seeds'][seed]['predictions'][name],r['gold']) for r in rows))
                assert counts==entry[metric]['correct_by_seed']
                checked+=1
        for pair,entry in section['contrasts'].items():
            name,ref = pair.split(' minus ')
            for metric,test in [('vanilla',lambda p,y:p[0]==y),('circular',lambda p,y:all(v==y for v in p))]:
                for i,seed in enumerate(metrics['seeds']):
                    changes = []
                    for r in rows:
                        pred = r['seeds'][seed]['predictions']
                        changes.append(int(test(pred[name],r['gold']))-int(test(pred[ref],r['gold'])))
                    assert changes.count(1)==entry[metric]['fixed_by_seed'][i]
                    assert changes.count(-1)==entry[metric]['harmed_by_seed'][i]
    store(report/'independent_recount.json',dict(source=sha256(path),verified_arm_metric_counts=checked,
            frames=2,pairs=len(group),groups=len(set(group.values())),all_transitions_match=True))


if __name__=='__main__':
    recount(Path(sys.argv[1]))
