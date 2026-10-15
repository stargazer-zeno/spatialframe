"""Answer-free dialogue construction and assistant-only trajectory supervision.

Called by trajectory training/inference runners. Inputs are the current image,
question and actual locator return; labels enter only teacher target builders.
Each assistant turn is one training example with all earlier turns masked. This
supervises actions and final states without teaching the model to invent tools.
"""
import json
from pathlib import Path

from .assisted_sft import AUX_INSTRUCTION, example
from .input_variants import parse as parse_answer

DECISION_INSTRUCTION = (
    'Answer the current question using the image, or request the automatic locator. '
    'The locator detects a target and its owner and anonymous shoulder/hip anchors; '
    'it can fail or select the wrong target and does not determine anatomical side. '
    'Use it only when useful. You may call it at most once. Return only JSON: '
    '{"action":"locate"} or {"action":"answer","semantic_answer":"left"} '
    '(semantic_answer may be left, right or unknown). Do not use Markdown. '
    'Body side means anatomical identity, not screen position.\nQuestion: '
)


def dumps(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def parse_action(text):
    """Strict schema, including duplicate-key rejection; no repaired predictions."""
    def unique(pairs):
        obj={}
        for key,value in pairs:
            if key in obj:
                raise ValueError('duplicate action key')
            obj[key]=value
        return obj
    try:
        value=json.loads(text,object_pairs_hook=unique)
        if value == {'action':'locate'}:
            return value,None
        if (isinstance(value,dict) and set(value)=={'action','semantic_answer'}
                and value['action']=='answer' and value['semantic_answer'] in ('left','right','unknown')):
            return value,None
        raise ValueError('invalid action schema')
    except (TypeError,ValueError) as exc:
        return None,'invalid_action: '+str(exc)


def first_turn(image,question):
    return dict(role='user',content=[dict(type='image',image=str(image)),
        dict(type='text',text=DECISION_INSTRUCTION+question)])


def public_observation(tool):
    """Project actual observations only; never expose IDs, paths or gold extras."""
    status=tool['status']
    if status not in ('ok','unavailable'):
        raise ValueError('nonterminal tool result')
    obs=tool['observations']
    if status=='unavailable' and obs:
        raise ValueError('failed tool has observations')
    value=dict(status=status,observations={})
    if status=='ok':
        value['observations']={key:obs[key] for key in
            ('target_box','subject_box','anonymous_anchors')}
        value['scores']={key:tool[key]['score'] for key in
            ('selected_owner','selected_target')}
    # Exception strings/candidate labels are retained in raw logs, not forwarded.
    return value


def tool_history(image,question,tool):
    """Two images at most: original, then actual overlay (none on failure)."""
    content=[]
    if tool['status']=='ok':
        content.append(dict(type='image',image=tool['view_path']))
    content.append(dict(type='text',text=(
        'Actual locator response; coordinates refer to original pixels. '
        'Treat observations as fallible; verify the requested target against the original.\n'
        +dumps(public_observation(tool))+'\nNo more tool calls. '+AUX_INSTRUCTION+question)))
    return [first_turn(image,question),dict(role='assistant',content=dumps({'action':'locate'})),
            dict(role='tool',content=content)]


def action_target(row,direct_text,fixed_text,tool_status):
    """Train-only counterfactual teacher; never called during policy inference.

    Call iff actual available-tool ST corrects a C0 error; otherwise supervise a
    direct accepted answer. This is machine-assisted, not human action evidence.
    """
    _,target=example(row,'answer')  # validates train and accepted provenance
    direct,_=parse_answer(direct_text,'C0');fixed,_=parse_answer(fixed_text,'ST')
    if tool_status not in ('ok','unavailable'):
        raise ValueError('terminal tool status required')
    useful=(tool_status=='ok' and direct!=target['semantic_answer'] and fixed==target['semantic_answer'])
    return dict(action='locate') if useful else dict(action='answer',**target)


def training_examples(row,item,tool,direct_text,fixed_text):
    """One decision plus one observed-tool final turn per main-train question.

    Final-turn examples include natural tool failures and do not supervise their
    forced historical call. Reviewed state is a target, never a tool observation.
    """
    if row['sample_id'] != item['sample_id'] or row['sample_id'] != tool['sample_id']:
        raise ValueError('trajectory ID mismatch')
    if row['question'] != item['question']:
        raise ValueError('trajectory question mismatch')
    target=action_target(row,direct_text,fixed_text,tool['status'])
    _,state=example(row,'state')
    return [dict(task='decision',history=[first_turn(item['image'],item['question'])],target=target),
            dict(task='tool_answer',history=tool_history(item['image'],item['question'],tool),target=state)]


def materialize(history):
    """Load PIL pixels so local paths are never rendered into model text."""
    from PIL import Image
    messages=[]
    for turn in history:
        content=turn['content']
        if isinstance(content,str):
            content=[dict(type='text',text=content)]
        if isinstance(content,list):
            copied=[]
            for part in content:
                if part['type']=='image':
                    with Image.open(Path(part['image'])) as source:
                        copied.append(dict(type='image',image=source.convert('RGB')))
                else:
                    copied.append(dict(part))
            content=copied
        messages.append(dict(role=turn['role'],content=content))
    return messages


def masked_batch(processor,history,target):
    """Mask the entire history, including earlier assistant actions and tools.

    Earlier assistant decisions receive their own supervised example. Comparing
    exact token prefixes fails closed if a chat-template change breaks masking.
    """
    import torch
    messages=materialize(history)
    kwargs=dict(tokenize=True,enable_thinking=False,return_dict=True,return_tensors='pt')
    prefix=processor.apply_chat_template(messages,add_generation_prompt=True,**kwargs)
    batch=processor.apply_chat_template(messages+[dict(role='assistant',content=[dict(type='text',text=dumps(target))])],
                                         add_generation_prompt=False,**kwargs)
    length=prefix['input_ids'].shape[1]
    if not torch.equal(batch['input_ids'][0,:length],prefix['input_ids'][0]):
        raise ValueError('unsafe assistant prefix masking')
    labels=batch['input_ids'].clone();labels[:,:length]=-100
    if int((labels!=-100).sum())==0:
        raise ValueError('empty assistant target')
    batch['labels']=labels
    return batch,dict(prefix_tokens=length,supervised_tokens=int((labels!=-100).sum()))
