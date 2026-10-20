"""Freeze six answer-only training groups without starting any training.

Usage: python -m mirrorframe.visual_training_prep protocol|build|check.
protocol records the original base initialization and all hyperparameters.
build binds actual views and separate labels into previews and accepted-only
manifests; check verifies real processor masks and a meta-only LoRA construction.
No optimizer, backward, model inference or checkpoint save is implemented here.
"""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import random

from .io import read_jsonl, write_json, write_jsonl, sha256
from .visual_questions import ROOT, ART, load
from .trajectory_policy import single_history
from .trajectory_dialogue import masked_batch

OUT=ART/'training'
GROUPS={
    'V320':dict(pool='old',variant='V2',epochs=1),
    'V640':dict(pool='all',variant='V2',epochs=1),
    'V320-Repeat':dict(pool='old',variant='V2',epochs=2),
    'R640':dict(pool='all',variant='C0',epochs=1),
    'T640':dict(pool='all',variant='T',epochs=1),
    'D640':dict(pool='all',variant='V3',epochs=1)}
MATRIX={'R640':['C0','V2'],'T640':['C0','T','V2'],
        'V640':['C0','T','V1','V2','V3','V4','VT'],
        'D640':['C0','V2','V3'],'V320':['C0','V2'],'V320-Repeat':['C0','V2']}


def directories(questions):
    questions=Path(questions)
    art=ART if questions==ROOT else ART/'revisions'/questions.name
    return questions,art,art/'training'


def protocol(questions=ROOT):
    questions,art,out=directories(questions)
    path=out/'protocol.json'
    if path.exists():raise FileExistsError('preserve frozen training protocol')
    old=json.loads(Path('artifacts/assisted_sft_v1/protocol.json').read_text())
    p=dict(version='visual_training_preparation_v2',model=old['model'],
        model_download=old['model_download'],model_identity_source='Previously verified pinned base; no large rehash',
        initial_adapter=None,independent_lora_initialization=True,seed=20260920,
        micro_batch=1,gradient_accumulation=8,learning_rate=1e-4,warmup_steps=8,
        scheduler='min(step/8, max(0,(total_steps-step)/(total_steps-8)))',
        weight_decay=.01,optimizer='torch.optim.AdamW',betas=[.9,.999],eps=1e-8,
        amsgrad=False,clip_norm=1.,dtype='bfloat16',attention='sdpa',
        lora_rank=8,lora_alpha=16,lora_dropout=0,lora_bias='none',
        lora_target_leaf_names=['q_proj','k_proj','v_proj','o_proj','in_proj_qkv'],
        lora_scope='Linear modules under language_model only',vision_frozen=True,
        gradient_checkpointing=True,use_reentrant=False,enable_input_require_grads=True,
        max_pixels=262144,max_new_tokens=256,do_sample=False,enable_thinking=False,
        max_images_per_example=1,supervision='Only final assistant semantic_answer JSON plus template ending tokens',
        groups=GROUPS,evaluation_matrix=MATRIX,evaluation_units=sum(map(len,MATRIX.values())),
        preview_target_pairs=dict(old_train=320,new_train=320,calibration=53,old_dev=100,new_eval=92),
        target_micro_sequences=14080,target_nominal_updates=1760,target_formal_answers=9310,
        extra_reviewed_calibration_diagnostic_max_answers=212,
        question_manifest_sha256=sha256(questions/'manifest.json'),
        status='Preparation only; formal training never launched',evidence_verified=False)
    write_json(path,p);print(path)


def build_examples(rows,labels,views,group,p):
    definition=GROUPS[group]
    candidates=[r for r in rows if r['split']=='old_train' or
                (definition['pool']=='all' and r['split']=='new_train')]
    candidates=sorted(candidates,key=lambda r:r['question_id'])
    order=list(range(len(candidates)));random.Random(p['seed']).shuffle(order)
    result=[]
    for epoch in range(definition['epochs']):
        for index in order:
            r=candidates[index];target=labels[r['question_id']]
            if target['question_version']!=r['question_version']:raise ValueError('stale supervision')
            observation=views[r['question_id']]
            if observation['question_version']!=r['question_version']:raise ValueError('stale observation')
            for task,v in enumerate(('C0',definition['variant'])):
                view=observation['views'][v]
                from .visual_prep_smoke import answer_prompt
                if view['prompt']!=answer_prompt(r['question'],view['coordinates']):
                    raise ValueError('formal question/prompt drift')
                result.append(dict(question_id=r['question_id'],pair_id=r['pair_id'],split=r['split'],
                    question=r['question'],question_version=r['question_version'],
                    epoch=epoch,task=task,variant=v,accepted=r['accepted'],
                    history=single_history(dict(image=view['image'],prompt=view['prompt'])),
                    target={'semantic_answer':target['semantic_answer']},
                    execution_key=observation['execution_key'],
                    execution_sha256=observation['execution_sha256'],
                    image_sha256=view['image_sha256'],evidence_verified=False))
    return result


def require_formal(rows, expected_sources):
    if not rows or not all(r['accepted'] is True and r['split'] in ('old_train','new_train') for r in rows):
        raise ValueError('pending or nontrain input cannot enter formal training')
    if len({r['pair_id'] for r in rows})!=expected_sources:
        raise ValueError('accepted source count differs; recalculate protocol before running')
    if any(set(r['target'])!={'semantic_answer'} for r in rows):
        raise ValueError('only answer supervision allowed')
    return rows


def build(questions=ROOT):
    questions,art,out=directories(questions)
    frozen,rows=load(questions);p=json.loads((out/'protocol.json').read_text())
    if p['question_manifest_sha256']!=sha256(questions/'manifest.json'):raise ValueError('question protocol changed')
    if (out/'manifest.json').exists():raise FileExistsError('preserve training dataset version')
    labels={r['question_id']:r for r in read_jsonl(questions/'supervision.jsonl')}
    views={r['question_id']:r for r in read_jsonl(art/'all_question_views.jsonl')}
    summary={}
    for group in GROUPS:
        examples=build_examples(rows,labels,views,group,p)
        formal=[r for r in examples if r['accepted']]
        source_count=len({r['pair_id'] for r in examples})
        formal_count=len({r['pair_id'] for r in formal})
        write_jsonl(out/(group+'_preview.jsonl'),examples)
        # Accepted-only manifest may be smaller than the named intended group.
        # require_formal rejects using that smaller list as a 640-source group.
        write_jsonl(out/(group+'_accepted_only.jsonl'),formal)
        summary[group]=dict(preview_sources=source_count,preview_sequences=len(examples),
            preview_updates=math.ceil(len(examples)/p['gradient_accumulation']),
            accepted_sources=formal_count,accepted_sequences=len(formal),
            accepted_updates_if_replanned=math.ceil(len(formal)/p['gradient_accumulation']),
            formal_ready=source_count==formal_count,epochs=GROUPS[group]['epochs'])
    counts=Counter(r['split'] for r in rows)
    accepted=Counter(r['split'] for r in rows if r['accepted'])
    eval_questions={k:counts[k] for k in ('calibration','old_dev','new_eval')}
    accepted_eval={k:accepted[k] for k in eval_questions}
    manifest=dict(status='preview_pending_acceptance',groups=summary,
        preview_updates=sum(r['preview_updates'] for r in summary.values()),
        preview_sequences=sum(r['preview_sequences'] for r in summary.values()),
        preview_evaluation_questions=eval_questions,accepted_evaluation_questions=accepted_eval,
        preview_formal_answers=sum(eval_questions.values())*19,
        accepted_formal_answers_if_replanned=sum(accepted_eval.values())*19,
        training_started=False,all_six_ready=all(x['formal_ready'] for x in summary.values()),
        artifacts={f.name:sha256(f) for f in out.glob('*.jsonl')},
        protocol_sha256=sha256(out/'protocol.json'),evidence_verified=False)
    if questions==ROOT:
        assert manifest['preview_updates']==1760 and manifest['preview_formal_answers']==9310
    write_json(out/'manifest.json',manifest);print(json.dumps(summary,indent=2))


def check(questions=ROOT):
    """Use the actual local processor; construct only meta tensors for LoRA."""
    questions,art,out=directories(questions)
    p=json.loads((out/'protocol.json').read_text())
    import torch
    from transformers import AutoProcessor,AutoConfig,AutoModelForImageTextToText
    from accelerate import init_empty_weights
    from peft import LoraConfig,get_peft_model
    torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=p['max_pixels']
    processor.image_processor.size['longest_edge']=p['max_pixels']
    views=read_jsonl(art/'smoke_question_views.jsonl')
    labels={r['question_id']:r for r in read_jsonl(questions/'supervision.jsonl')}
    masks=[]
    # Every representation on both reference frames, success and failure images.
    for row in views:
        for variant,v in row['views'].items():
            target={'semantic_answer':labels[row['question_id']]['semantic_answer']}
            batch,mask=masked_batch(processor,single_history(dict(image=v['image'],prompt=v['prompt'])),target)
            ids=batch['input_ids'][0];lab=batch['labels'][0];n=mask['prefix_tokens']
            assert torch.all(lab[:n]==-100) and torch.equal(lab[n:],ids[n:])
            tail=processor.tokenizer.decode(ids[n:],skip_special_tokens=False)
            assert json.dumps(target,ensure_ascii=False,separators=(',',':')) in tail
            assert '<|im_end|>' in tail
            assert not any(x in tail for x in ('body_identity','state','action'))
            masks.append(dict(question_id=row['question_id'],variant=variant,**mask,
                              supervised_text=tail,input_tokens=len(ids)))
    # No pretrained tensor is loaded or written; validate exact target paths.
    config=AutoConfig.from_pretrained(p['model'],local_files_only=True)
    with init_empty_weights():
        base=AutoModelForImageTextToText.from_config(config,torch_dtype=torch.bfloat16)
        targets=[name for name,module in base.named_modules() if 'language_model' in name
                 and name.rsplit('.',1)[-1] in p['lora_target_leaf_names']
                 and isinstance(module,torch.nn.Linear)]
        if not targets:raise ValueError('no supported language projections')
        model=get_peft_model(base,LoraConfig(r=p['lora_rank'],lora_alpha=p['lora_alpha'],
            lora_dropout=0,bias='none',target_modules=targets,task_type='CAUSAL_LM'))
    assert all(param.is_meta for param in model.parameters())
    assert not any(param.requires_grad for name,param in model.named_parameters() if 'visual' in name)
    trainable=[name for name,param in model.named_parameters() if param.requires_grad]
    assert trainable and all('lora_' in name for name in trainable)
    write_json(out/'supervision_init_check.json',dict(status='passed',mask_examples=masks,
        lora_targets=targets,trainable_names=trainable,meta_only=True,pretrained_weights_loaded=False,
        adapter_loaded=False,optimizer_created=False,training_started=False,
        base_config_sha256=sha256(Path(p['model'])/'config.json'),
        protocol_sha256=sha256(out/'protocol.json'),evidence_verified=False))
    print('Actual processor masks:',len(masks),'meta LoRA targets:',len(targets))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['protocol','build','check'])
    parser.add_argument('--questions',default=str(ROOT))
    args=parser.parse_args();globals()[args.action](args.questions)
