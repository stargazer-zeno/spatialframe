"""Evaluate completed assisted SFT with unchanged fixed observation conditions.

Usage: python -m mirrorframe.assisted_sft_eval run|report --run TRAIN_RUN.
Reads the frozen train protocol, final adapter and prior raw baselines; writes
new immutable predictions and compact before/after metrics. Never selects a
checkpoint using dev. No tool calls or annotation edits are performed.
"""
import argparse
import json
import os
from pathlib import Path
import time

from .assisted_sft import ROOT, DATA, verify
from .expansion_diagnostic import prompt, run_id
from .io import read_jsonl, write_json, write_jsonl, sha256
from .paired_diagnostic import parse
from .paired_report import unique, score, transitions
from .overlay_report import pair_transition

GROUPS=('C0','CR','CT')


def adapter_identity(training):
    training=Path(training)
    summary=json.loads((training/'training.json').read_text())
    if summary['status']!='training_complete' or summary['micro_steps']!=1280 or summary['optimizer_steps']!=160:
        raise ValueError('complete final training checkpoint required')
    if json.loads((training/'config.json').read_text())['protocol_sha256']!=sha256(ROOT/'protocol.json'):
        raise ValueError('training protocol differs')
    for path,digest in summary['adapter_sha256'].items():
        if sha256(training/path)!=digest:raise ValueError('adapter modified')
    return summary


def baselines(inputs):
    output={g:[] for g in GROUPS};hashes={}
    for folder in sorted({r['base_results'] for r in inputs.values()}):
        parent=Path(folder).parent
        manifest=json.loads((parent/'artifact_manifest.json').read_text())
        recorded=manifest.get('files',manifest.get('artifact_sha256',{}))
        protocol=json.loads((parent/'protocol.json').read_text())
        current=json.loads((ROOT/'protocol.json').read_text())
        for key in ('model_download','max_pixels','max_new_tokens','seed'):
            if protocol[key]!=current[key]:raise ValueError('base experimental conditions differ: '+key)
        for group in GROUPS:
            file=Path(folder)/f'dev_{group}.jsonl'
            # Prior artifact manifests anchor the exact raw output identities.
            digest=sha256(file);hashes[str(file)]=digest
            if recorded.get(str(file))!=digest:
                # fixed_tool_v1 stores its compact hashes under artifacts.
                indexed=manifest.get('artifacts',{})
                if indexed.get(str(file))!=digest:
                    raise ValueError('baseline raw hash not anchored by artifact manifest: '+str(file))
            for row in read_jsonl(file):
                sid=row['sample_id'];item=inputs[sid]
                image_key,digest_key={'C0':('image','image_sha256'),'CR':('review_image','review_sha256'),
                                      'CT':('tool_image','tool_sha256')}[group]
                if row['image_sha256']!=item[digest_key] or row['prompt_sha256']!=item['prompt_sha256']:
                    raise ValueError('base inputs differ')
                if (row['semantic_answer'],row['reason'])!=parse(row['raw']['text']):
                    raise ValueError('cached baseline parse differs')
                output[group].append(row)
    for group in GROUPS:
        if set(unique(output[group]))!=set(inputs):raise ValueError('base coverage differs')
    return output,hashes


def run(training):
    protocol=verify();training=Path(training);summary=adapter_identity(training)
    inputs=json.loads((ROOT/'eval_inputs.json').read_text());base,base_hashes=baselines(inputs)
    output=Path('artifacts/runs')/run_id('assisted_sft_eval');output.mkdir(parents=True)
    write_json(ROOT/'evaluation_execution.json',dict(path=str(output),training=str(training),status='starting'))
    try:
        from .overlay_diagnostic import free_gpus
        began=time.monotonic()
        while True:
            available,raw=free_gpus()
            if available:break
            if time.monotonic()-began>=60:raise RuntimeError('GPU wait timeout; no background waiter')
            time.sleep(min(10,max(0,60-(time.monotonic()-began))))
        gpu,uuid=available[0];os.environ['CUDA_VISIBLE_DEVICES']=uuid
        from .provenance import snapshot
        write_json(output/'config.json',dict(training=str(training),adapter_sha256=summary['adapter_sha256'],
            base_hashes=base_hashes,protocol_sha256=sha256(ROOT/'protocol.json'),
            evaluation_source_sha256=sha256(__file__),provenance=snapshot(output,protocol['model'])))
        write_json(output/'gpu.json',dict(index=gpu,uuid=uuid,before_load=raw))
        import torch
        from .model import HFPolicy
        torch.manual_seed(protocol['seed']);torch.set_num_threads(4)
        policy=HFPolicy(protocol['model'],max_new_tokens=protocol['max_new_tokens'],
            max_pixels=protocol['max_pixels'],adapter=str(training/'adapter'))
        for group in GROUPS:
            with (output/f'dev_{group}.jsonl').open('x') as stream:
                for i,item in enumerate(sorted(inputs.values(),key=lambda x:x['sample_id'])):
                    image_key,digest_key={'C0':('image','image_sha256'),'CR':('review_image','review_sha256'),
                                          'CT':('tool_image','tool_sha256')}[group]
                    torch.cuda.reset_peak_memory_stats()
                    raw=policy.generate([item[image_key]],prompt(item,group));answer,reason=parse(raw['text'])
                    record=dict(sample_id=item['sample_id'],group=group,model_input=dict(question=item['question'],observations={}),
                        image_path=item[image_key],image_sha256=item[digest_key],prompt_sha256=item['prompt_sha256'],
                        raw=raw,semantic_answer=answer,reason=reason)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                    write_json(output/'status.json',dict(status='inference',group=group,records=i+1))
            print('COMPLETE',group,len(inputs),flush=True)
        write_json(output/'status.json',dict(status='complete',records=len(inputs)*3))
        write_json(ROOT/'evaluation_execution.json',dict(path=str(output),training=str(training),status='complete'))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc)))
        write_json(ROOT/'evaluation_execution.json',dict(path=str(output),training=str(training),status='failed',error=repr(exc)))
        raise


def report(run_path):
    protocol=verify();run_path=Path(run_path)
    if json.loads((run_path/'status.json').read_text())!=dict(status='complete',records=480):
        raise ValueError('evaluation not complete')
    config=json.loads((run_path/'config.json').read_text());adapter_identity(config['training'])
    if config['protocol_sha256']!=sha256(ROOT/'protocol.json'):raise ValueError('eval protocol mismatch')
    inputs=json.loads((ROOT/'eval_inputs.json').read_text());base,hashes=baselines(inputs)
    if hashes!=config['base_hashes']:raise ValueError('baseline changed')
    gold=[r for r in read_jsonl(DATA) if r['split']=='dev'];metrics={};details={};predictions={}
    for group in GROUPS:
        after=read_jsonl(run_path/f'dev_{group}.jsonl')
        if set(unique(after))!=set(inputs):raise ValueError('SFT prediction coverage mismatch')
        before=unique(base[group])
        for row in after:
            old=before[row['sample_id']]
            for key in ('model_input','image_sha256','prompt_sha256'):
                if row[key]!=old[key]:raise ValueError('before/after input mismatch')
            for key in ('input_tokens','visual_tokens'):
                if row['raw'][key]!=old['raw'][key]:raise ValueError('token budgets differ')
            if row['raw']['generated_tokens']>protocol['max_new_tokens']:raise ValueError('output budget exceeded')
            if (row['semantic_answer'],row['reason'])!=parse(row['raw']['text']):raise ValueError('SFT parse mismatch')
        for name,records in [('base_'+group,base[group]),('sft_'+group,after)]:
            metrics[name],details[name]=score(gold,records);predictions[name]=records
    comparisons={}
    for a,b in [('base_'+g,'sft_'+g) for g in GROUPS]+[(p+'C0',p+g) for p in ('base_','sft_') for g in ('CR','CT')]:
        comparisons[a+'__'+b]=dict(**transitions(gold,details[a],details[b]),
            pairs=pair_transition(gold,details[a],details[b]),
            frames={f:transitions([r for r in gold if r['frame']==f],details[a],details[b]) for f in ('body','screen')})
    out=ROOT/'results';out.mkdir(exist_ok=False)
    for name,records in predictions.items():write_jsonl(out/(name+'.jsonl'),records)
    write_json(out/'metrics.json',dict(groups=metrics,comparisons=comparisons,evidence_verified=False,
        scope=protocol['scope'],attribution=protocol['attribution']))
    write_json(out/'run_index.json',dict(run=str(run_path),config=config,files={str(p):sha256(p) for p in sorted(out.glob('*'))}))
    print(json.dumps({k:dict(correct=round(v['accuracy']*v['n']),pairs=round(v['pair_accuracy']*v['pair_n'])) for k,v in metrics.items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['run','report'])
    parser.add_argument('--run',required=True,help='Training run for run; completed evaluation run for report')
    args=parser.parse_args()
    if args.action=='run':run(args.run)
    else:report(args.run)
