"""Answer-only, single-V3 dialogue for visual-agent-v1 runners and training.

Inputs: original pixels/question and a real minimal observation. Outputs: bounded
histories, strict actions, and measured predictions. Gold never enters inference.
"""
from .trajectory_dialogue import dumps, parse_action

INSTRUCTION = (
    '按当前问题判断身体自身左右或画面左右，不混淆两者。可以直接回答，或请求一次V3自动视觉辅助。'
    '辅助图中橙框为目标，蓝框为人物，绿点为匿名关节点，不编码身体左右。自动观察可能错误或不可用，'
    '应结合原图问题判断，仅在有用时调用。最多调用一次。只返回JSON，不要解释或代码围栏：'
    '{"action":"locate"}或{"action":"answer","semantic_answer":"left"}。'
    'semantic_answer只能为left、right或unknown。\n'
)
C0_CONSTRAINT = '本次固定直接回答，禁止调用工具。\n'
FINAL_INSTRUCTION = '工具调用已结束，不得再次调用。结合原图与实际返回回答当前问题，只返回{"action":"answer","semantic_answer":"left"}，答案可为left、right或unknown。'


def first_turn(image, question, direct=False):
    return dict(role='user', content=[dict(type='image', image=str(image)),
        dict(type='text', text=INSTRUCTION+(C0_CONSTRAINT if direct else '')+'当前问题：'+question)])


def tool_history(image, question, tool, call_text=None):
    if tool['status'] not in ('ok','unavailable'):
        raise ValueError('terminal actual tool required')
    content=[]
    if tool['status']=='ok':
        if not tool.get('view_path'):raise ValueError('successful V3 image missing')
        content.append(dict(type='image',image=tool['view_path']))
    content.append(dict(type='text',text=dumps(dict(status=tool['status']))+'\n'+FINAL_INSTRUCTION))
    return [first_turn(image,question),dict(role='assistant',content=call_text or dumps(dict(action='locate'))),
            dict(role='tool',content=content)]


def answer(text):
    action, error = parse_action(text)
    if error:return None,error
    if action['action']!='answer':return None,'invalid_final_action'
    return action['semantic_answer'],None


def evaluate_one(policy, image, question, mode, provider):
    if mode not in ('C0','FIXED','DYNAMIC'):raise ValueError('unknown mode')
    turns=[];tool=None;action=None;reason=None;prediction=None
    if mode!='FIXED':
        history=[first_turn(image,question,direct=mode=='C0')]
        raw=policy.generate(history,32 if mode=='DYNAMIC' else 256)
        turns.append(dict(kind='decision' if mode=='DYNAMIC' else 'answer',history=history,raw=raw))
        action,reason=parse_action(raw['text'])
        if mode=='C0':prediction,reason=answer(raw['text'])
        elif action and action['action']=='answer':prediction=action['semantic_answer']
    if mode=='FIXED' or (mode=='DYNAMIC' and action and action['action']=='locate'):
        tool=provider(image,question)
        # Canonical serialization makes FIXED and DYNAMIC observation histories identical.
        history=tool_history(image,question,tool)
        raw=policy.generate(history,256-sum(t['raw']['generated_tokens'] for t in turns))
        turns.append(dict(kind='tool_answer',history=history,raw=raw))
        prediction,reason=answer(raw['text'])
    cost={k:sum(t['raw'][k] for t in turns) for k in
          ('generated_tokens','input_tokens','visual_tokens','elapsed_seconds','generation_seconds')}
    cost['peak_gpu_bytes']=max(t['raw']['peak_gpu_bytes'] for t in turns)
    cost['image_encodings']=sum(sum(p['type']=='image' for h in t['history'] if isinstance(h['content'],list)
                                   for p in h['content']) for t in turns)
    cost['decision_tokens']=turns[0]['raw']['generated_tokens'] if mode=='DYNAMIC' else 0
    cost['action_tokens']=cost['decision_tokens'] if tool else 0
    cost['answer_tokens']=cost['generated_tokens']-cost['action_tokens']
    return dict(mode=mode,turns=turns,action=action,semantic_answer=prediction,reason=reason,
        tool=tool,tool_requests=int(tool is not None),cost=cost,evidence_verified=False)


def weights(nc, nd):
    if nc<0 or nd<0 or nc+nd==0:raise ValueError('invalid action counts')
    w=min(4.,max(1.,nd/nc)) if nc else 1.
    mean=(nc*w+nd)/(nc+nd)
    return dict(call_raw=w,call=w/mean,direct=1/mean,tool_answer=1.)
