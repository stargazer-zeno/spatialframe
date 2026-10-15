"""Audit prepared supervision and completed warm-start trajectory/control SFT.

Usage: conda run -n spatialframe python scripts/check_trajectory_training.py
--variant policy|control [--smoke] [--prepared-only]. Inputs frozen train data,
real teachers, accepted labels and optional completed adapter; outputs compact
audit/step records. Checks actual weights on CPU; never loads the base model,
starts an optimizer, modifies annotations or copies weights into Git artifacts.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil

from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.trajectory_training import ROOT,verify
from mirrorframe.trajectory_dialogue import first_turn,tool_history,dumps
from mirrorframe.trajectory_policy import single_history
from mirrorframe.assisted_sft import AUX_INSTRUCTION
from mirrorframe.expansion_diagnostic import prompt
from check_trajectory_results import semantic


def accepted_target(row,state):
    target=dict(semantic_answer=row['semantic_answer'])
    if state:target['state']={key:row[key] for key in ('frame','target_box','owner_box','body_identity')}
    return target


def check_supervision(variant,p):
    """Independently rebuild labels and order, including the useful-call rule."""
    gold={r['sample_id']:r for r in read_jsonl('data/annotations/assisted_reviewed_v3/pairs.jsonl') if r['split']=='train'}
    items={r['sample_id']:r for r in json.loads((ROOT/'train_inputs.json').read_text())}
    if set(items)!=set(gold) or len(gold)!=640:raise ValueError('train coverage mismatch')
    tools={r['sample_id']:r for r in read_jsonl(p['tools']['path'])}
    teachers={g:{r['sample_id']:r for r in read_jsonl(identity['path'])} for g,identity in p['teachers'].items()}
    rows=read_jsonl(ROOT/('train_'+variant+'.jsonl'))
    tasks=('decision','tool_answer') if variant=='policy' else ('answer','state')
    expected=[(sid,task) for sid in sorted(gold) for task in tasks]
    random.Random(p['seed']).shuffle(expected)
    if [(r['sample_id'],r['task']) for r in rows]!=expected:raise ValueError('frozen training order/coverage mismatch')
    actions=Counter()
    for row in rows:
        sid=row['sample_id'];truth=gold[sid];item=items[sid];tool=tools[sid]
        if row['split']!='train' or row['evidence_verified'] is not False or row['source_group']!=truth['source_group']:
            raise ValueError('training provenance mismatch')
        if item['question']!=truth['question']:raise ValueError('question mismatch')
        if variant=='policy':
            if row['label_origin']!='machine_assisted_counterfactual_and_reviewed_state':raise ValueError('action provenance')
            if row['task']=='decision':
                direct=semantic(teachers['C0'][sid]['raw']['text'])
                fixed=semantic(teachers['ST'][sid]['raw']['text'],state=True)
                useful=tool['status']=='ok' and fixed==truth['semantic_answer'] and direct!=truth['semantic_answer']
                target={'action':'locate'} if useful else dict(action='answer',semantic_answer=truth['semantic_answer'])
                history=[first_turn(item['image'],item['question'])];actions[target['action']]+=1
            else:
                target=accepted_target(truth,True);history=tool_history(item['image'],item['question'],tool)
        else:
            if row['label_origin']!=truth['label_origin']:raise ValueError('control provenance')
            state=row['task']=='state';target=accepted_target(truth,state)
            text=AUX_INSTRUCTION+item['question'] if state else prompt(dict(question=item['question']),'C0')
            history=single_history(dict(image=item['image'],prompt=text))
        if row['target']!=target:raise ValueError('accepted target or counterfactual action mismatch')
        if row['history']!=history:raise ValueError('training history mismatch')
    if variant=='policy' and dict(actions)!=p['actions']:raise ValueError('action class totals differ')
    return rows,dict(examples=len(rows),unique_questions=len(gold),tasks=dict(Counter(r['task'] for r in rows)),
                     actions=dict(actions),order_and_targets_verified=True,train_only_verified=True)


def check_steps(rows,steps,tokenizer,accumulation):
    if len(steps)!=len(rows):raise ValueError('incomplete optimizer coverage')
    tokens=0
    for number,(row,step) in enumerate(zip(rows,steps),1):
        if (step['micro_step'],step['sample_id'],step['task'])!=(number,row['sample_id'],row['task']):
            raise ValueError('optimizer order mismatch')
        if step['optimizer_step']!=number//accumulation:raise ValueError('optimizer step count mismatch')
        if not math.isfinite(step['loss']):raise ValueError('nonfinite training loss')
        # The actual-template prefix probe established these target boundaries.
        count=len(tokenizer.encode(dumps(row['target'])+'<|im_end|>\n',add_special_tokens=False))
        if step['supervised_tokens']!=count:raise ValueError('assistant supervision token count mismatch')
        if not step['input_tokens']>count or step['visual_tokens']<=0:raise ValueError('missing masked context/image')
        tokens+=count
    return tokens


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=['policy','control'],required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--prepared-only',action='store_true')
    args=parser.parse_args();p=verify();rows,prepared=check_supervision(args.variant,p)
    if args.prepared_only:
        out=ROOT/('supervision_'+args.variant+'_audit.json')
        if out.exists():raise FileExistsError(out)
        write_json(out,dict(status='passed',**prepared,train_sha256=sha256(ROOT/('train_'+args.variant+'.jsonl')),
            checker_sha256=sha256(__file__)))
        print(json.dumps(prepared));return
    suffix=args.variant+('_smoke' if args.smoke else '')
    index=json.loads((ROOT/('training_'+suffix+'_execution.json')).read_text());run=Path(index['path'])
    if index['status']!='complete' or index['smoke']!=args.smoke:raise ValueError('complete matching training required')
    config=json.loads((run/'config.json').read_text());summary=json.loads((run/'training.json').read_text())
    if summary!=index or config['protocol_sha256']!=sha256(ROOT/'training_protocol.json'):raise ValueError('training identity mismatch')
    for name,digest in config['provenance']['source_sha256'].items():
        if sha256(run/'source_snapshot'/name)!=digest:raise ValueError('training snapshot changed')
    for name,digest in p['source_sha256'].items():
        if sha256(run/'source_snapshot'/(name+'.py'))!=digest:raise ValueError('frozen training source differs')
    if args.smoke:rows=rows[:8]
    from transformers import AutoTokenizer
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(p['model'],local_files_only=True)
    steps=read_jsonl(run/'steps.jsonl');tokens=check_steps(rows,steps,tokenizer,p['gradient_accumulation'])
    if summary['micro_steps']!=len(rows) or summary['optimizer_steps']!=len(rows)//p['gradient_accumulation']:
        raise ValueError('summary optimizer count mismatch')
    if summary['supervised_tokens']!=tokens:raise ValueError('summary supervision count mismatch')
    for key in ('input_tokens','visual_tokens'):
        if summary[key]!=sum(step[key] for step in steps):raise ValueError('summary token cost mismatch')
    if not math.isclose(summary['mean_loss'],sum(step['loss'] for step in steps)/len(steps),rel_tol=1e-9):
        raise ValueError('summary loss mismatch')
    for name,digest in summary['adapter_sha256'].items():
        if sha256(run/name)!=digest:raise ValueError('saved adapter identity changed')
    before=load_file(str(Path(p['initial_adapter'])/'adapter_model.safetensors'))
    after=load_file(str(run/'adapter/adapter_model.safetensors'))
    if set(before)!=set(after) or any('lora_' not in name or 'visual' in name for name in after):
        raise ValueError('adapter tensor scope mismatch')
    if summary['trainable_parameters']!=sum(value.numel() for value in after.values()):
        raise ValueError('trainable parameter count differs from saved adapter')
    delta=sum(float((after[name].float()-before[name].float()).abs().sum()) for name in sorted(before))
    if not math.isfinite(delta) or delta<=0 or not math.isclose(delta,summary['parameter_l1_change'],rel_tol=1e-5,abs_tol=1e-5):
        raise ValueError('actual saved parameter update mismatch')
    out=ROOT/('training_'+suffix);out.mkdir(exist_ok=False)
    for name in ('steps.jsonl','training.json','config.json','status.json','gpu.json'):shutil.copyfile(run/name,out/name)
    write_json(out/'audit.json',dict(status='passed',supervision=prepared,micro_steps=len(rows),
        optimizer_steps=summary['optimizer_steps'],supervised_tokens=tokens,actual_parameter_l1_change=delta,
        actual_adapter_changed=True,source_snapshot_verified=True,adapter_sha256=summary['adapter_sha256'],
        steps_sha256=sha256(out/'steps.jsonl'),checker_sha256=sha256(__file__),
        evidence_verified=False,scope='Train-target/order/token/weight audit; no claim of evaluation accuracy.'))
    print(out)


if __name__=='__main__':main()
