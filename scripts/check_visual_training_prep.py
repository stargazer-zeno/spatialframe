"""Independently audit six prepared groups and reject pending formal inputs.

Usage: python scripts/check_visual_training_prep.py [--formal GROUP].
Reads frozen question/label/view records and all generated training examples,
verifies scope/order/answer-only supervision and actual accepted denominators.
Does not load weights, train, predict answers or accept any new source.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.visual_questions import ROOT,ART,load
from mirrorframe.visual_training_prep import require_formal,directories
from mirrorframe.visual_prep_smoke import answer_prompt
from mirrorframe.trajectory_policy import single_history


def main(formal=None,questions_root=ROOT):
    questions_root,art,out=directories(questions_root)
    p=json.loads((out/'protocol.json').read_text())
    if formal is not None and formal not in p['groups']:
        raise ValueError('unknown formal group')
    m=json.loads((out/'manifest.json').read_text())
    _,questions=load(questions_root);by_id={r['question_id']:r for r in questions}
    labels={r['question_id']:r for r in read_jsonl(questions_root/'supervision.jsonl')}
    views={r['question_id']:r for r in read_jsonl(art/'all_question_views.jsonl')}
    assert p['initial_adapter'] is None and p['independent_lora_initialization']
    assert p['model']=='/root/nas/model/Qwen3.5-4B'
    assert (p['micro_batch'],p['gradient_accumulation'],p['learning_rate'],p['seed'])==(1,8,1e-4,20260920)
    assert (p['lora_rank'],p['lora_alpha'],p['lora_dropout'])==(8,16,0)
    assert sum(map(len,p['evaluation_matrix'].values()))==19
    expected={'V320':(320,1280,'V2',1),'V640':(640,2560,'V2',1),
        'V320-Repeat':(320,2560,'V2',2),'R640':(640,2560,'C0',1),
        'T640':(640,2560,'T',1),'D640':(640,2560,'V3',1)}
    groups={};stats={}
    for group,(sources,sequences,second,epochs) in expected.items():
        file=out/(group+'_preview.jsonl')
        assert sha256(file)==m['artifacts'][file.name]
        rows=read_jsonl(file);groups[group]=rows
        assert len(rows)==sequences and len({r['pair_id'] for r in rows})==sources
        counts=Counter()
        for r in rows:
            q=by_id[r['question_id']];v=views[r['question_id']]['views'][r['variant']]
            assert q['split'] in ('old_train','new_train')
            if sources==320:assert q['split']=='old_train'
            assert r['question']==q['question'] and r['question_version']==q['question_version']
            assert r['accepted']==q['accepted']
            assert r['target']=={'semantic_answer':labels[r['question_id']]['semantic_answer']}
            assert r['history']==single_history(dict(image=v['image'],prompt=answer_prompt(q['question'],v['coordinates'])))
            assert r['image_sha256']==v['image_sha256']
            assert r['execution_key']==views[r['question_id']]['execution_key']
            assert r['variant']==('C0' if r['task']==0 else second)
            counts[(r['question_id'],r['epoch'],r['task'])]+=1
        assert all(n==1 for n in counts.values()) and {r['epoch'] for r in rows}==set(range(epochs))
        for qid in {r['question_id'] for r in rows}:
            assert all(counts[(qid,e,t)]==1 for e in range(epochs) for t in (0,1))
        accepted=read_jsonl(out/(group+'_accepted_only.jsonl'))
        assert accepted==[r for r in rows if r['accepted']]
        ready=True
        try:require_formal(accepted,sources)
        except ValueError:ready=False
        assert ready==m['groups'][group]['formal_ready']
        if formal==group:require_formal(accepted,sources)
        stats[group]=dict(sources=sources,sequences=len(rows),nominal_updates=len(rows)//8,
                         accepted_sources=len({r['pair_id'] for r in accepted}),formal_ready=ready)
    strip_epoch=lambda rows:[{k:v for k,v in r.items() if k!='epoch'} for r in rows]
    repeat=groups['V320-Repeat']
    assert strip_epoch(repeat[:1280])==strip_epoch(repeat[1280:])==strip_epoch(groups['V320'])
    baseline=[r for r in groups['V640'] if r['task']==0]
    for group in ('R640','T640','D640'):
        assert [r for r in groups[group] if r['task']==0]==baseline
    mask=json.loads((out/'supervision_init_check.json').read_text())
    assert mask['status']=='passed' and len(mask['mask_examples'])==140
    assert mask['meta_only'] and not mask['pretrained_weights_loaded'] and not mask['adapter_loaded']
    assert not mask['optimizer_created'] and not mask['training_started']
    assert sum(x['nominal_updates'] for x in stats.values())==1760
    assert m['preview_formal_answers']==19*(106+200+184)==9310
    actual_new=sum(r['accepted'] and r['split']=='new_train' and r['frame']=='body' for r in questions)
    actual_eval=sum(r['accepted'] and r['split']=='new_eval' for r in questions)
    assert m['accepted_evaluation_questions']['new_eval']==actual_eval
    if questions_root==ROOT:assert actual_new==actual_eval==0
    write_json(out/'audit.json',dict(status='passed',groups=stats,
        micro_sequences_checked=sum(len(r) for r in groups.values()),
        preview_nominal_updates=1760,preview_formal_answers=9310,actual_new_train_acceptance=actual_new,
        actual_new_evaluation_acceptance=actual_eval//2,
        initialization_and_mask_evidence_sha256=sha256(out/'supervision_init_check.json'),
        training_started=False,evidence_verified=False))
    print('Training preparation audit passed; pending data is excluded from formal lists')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--formal')
    p.add_argument('--questions',default=str(ROOT));a=p.parse_args()
    main(a.formal,a.questions)
