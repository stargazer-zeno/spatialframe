"""Bounded learned tool dispatch with auditable per-turn inference costs.

Called by trajectory evaluators with an image/question and a lazy actual-tool
provider. The decision cannot see tool outputs or gold before selecting locate.
Fixed controls use the same backend and at most the same two distinct views.
"""
import time

from .trajectory_dialogue import first_turn,tool_history,materialize,parse_action
from .input_variants import request,parse

MAX_OUTPUT_TOKENS=256
MAX_DECISION_TOKENS=32
MAX_PIXELS_PER_IMAGE=262144
GROUPS=('C0','ST','FIXED','DYNAMIC')


class DialoguePolicy:
    """Use an already-loaded HFPolicy; no second model or hidden oracle."""
    def __init__(self,policy):
        self.policy=policy

    def generate(self,history,max_new_tokens):
        policy=self.policy;torch=policy.torch
        started=time.perf_counter()
        messages=materialize(history)
        batch=policy.processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_dict=True,return_tensors='pt').to(policy.model.device)
        tick=time.perf_counter()
        with torch.inference_mode():
            output=policy.model.generate(**batch,max_new_tokens=max_new_tokens,do_sample=False)
        torch.cuda.synchronize()
        new=output[:,batch['input_ids'].shape[1]:]
        return dict(text=policy.processor.batch_decode(new,skip_special_tokens=True)[0],
            input_tokens=int(batch['input_ids'].shape[1]),generated_tokens=int(new.shape[1]),
            elapsed_seconds=time.perf_counter()-started,generation_seconds=time.perf_counter()-tick,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//policy.processor.image_processor.merge_size**2)
                if 'image_grid_thw' in batch else 0)


def single_history(payload):
    return [dict(role='user',content=[dict(type='image',image=payload['image']),
                                     dict(type='text',text=payload['prompt'])])]


def evaluate_one(policy,item,group,tool_provider):
    """Run one independent question; provider called zero or one time.

    Cached real observations are permitted, but the evaluator must label replay
    timing and charge original backend costs separately from observed wall time.
    """
    if group not in GROUPS:raise ValueError('unsupported policy group')
    turns=[];tool=None;reason=None;answer=None;action=None
    if group=='DYNAMIC':
        history=[first_turn(item['image'],item['question'])]
        raw=policy.generate(history,MAX_DECISION_TOKENS)
        turns.append(dict(kind='decision',history=history,raw=raw))
        action,reason=parse_action(raw['text'])
        if action is not None and action['action']=='answer':
            answer=action['semantic_answer']
        elif action is not None:
            tool=tool_provider()
            history=tool_history(item['image'],item['question'],tool)
            # Preserve the model's actual action text in subsequent context.
            history[1]['content']=raw['text']
            remaining=MAX_OUTPUT_TOKENS-raw['generated_tokens']
            if remaining<=0:raise ValueError('decision exhausted output budget')
            raw=policy.generate(history,remaining)
            turns.append(dict(kind='tool_answer',history=history,raw=raw))
            answer,reason=parse(raw['text'],'ST')
    else:
        if group!='C0':tool=tool_provider()
        if group=='FIXED':
            history=tool_history(item['image'],item['question'],tool)
        else:
            history=single_history(request(item,group,tool))
        raw=policy.generate(history,MAX_OUTPUT_TOKENS)
        turns.append(dict(kind='fixed_answer',history=history,raw=raw))
        answer,reason=parse(raw['text'],'ST' if group=='FIXED' else group)
    tokens=sum(t['raw']['generated_tokens'] for t in turns)
    if tokens>MAX_OUTPUT_TOKENS:raise ValueError('generated output budget exceeded')
    return dict(semantic_answer=answer,reason=reason,action=action,turns=turns,
        tool_invocations=int(tool is not None),tool_status=tool['status'] if tool is not None else 'not_called',
        tool_calls=tool['tool_calls'] if tool is not None else 0,
        tool_seconds=tool['elapsed_seconds'] if tool is not None else 0,
        generated_tokens=tokens,input_tokens=sum(t['raw']['input_tokens'] for t in turns),
        visual_tokens=sum(t['raw']['visual_tokens'] or 0 for t in turns),
        answer_seconds=sum(t['raw']['elapsed_seconds'] for t in turns))
