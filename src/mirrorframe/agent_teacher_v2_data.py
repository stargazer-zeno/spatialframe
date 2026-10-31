"""Strict fair-teacher opportunity audit and matched two-slot data builder.

Called after complete agent_teacher_v2 teacher inference. Inputs are immutable
raw, accepted train gold and exact replay; outputs opportunity rows and two
matched 2560-slot datasets. Gold is used only for scoring and assistant targets.
"""
from collections import Counter
import json
from pathlib import Path
from .agent_teacher_v2 import ART, read_protocol
from .pipeline_resources import ART as PARENT_ART, Replay
from .io import read_jsonl, write_json, write_jsonl, sha256
from .visual_agent_dialogue import answer, first_turn, tool_history
from .pipeline_v1 import FORCED_PREFIX


def classify(dtext,ttext,gold,status):
    if status not in ('ok','unavailable') or gold not in ('left','right'):raise ValueError('invalid status/gold')
    d,de=answer(dtext);t,te=answer(ttext)
    dc=d==gold and de is None;tc=t==gold and te is None
    call=de is None and d in ('left','right') and not dc and tc and status=='ok'
    direct=dc and not tc
    category=('both_correct' if dc and tc else 'direct_wrong_tool_correct' if tc else
              'direct_correct_tool_wrong' if dc else 'both_wrong')
    return dict(d=d,t=t,d_correct=dc,t_correct=tc,d_format_failure=de is not None,
        t_format_failure=te is not None,d_unknown=d=='unknown',t_unknown=t=='unknown',
        tool_status=status,correctness_category=category,
        category=category if status=='ok' else 'tool_unavailable',call=call,direct=direct,
        active=call or direct,oracle_correct=dc or tc)


def build(teacher):
    p=read_protocol();teacher=Path(teacher)
    state=json.loads((teacher/'status.json').read_text());cfg=json.loads((teacher/'config.json').read_text())
    if state['status']!='complete' or sha256(teacher/'raw.jsonl')!=state['raw_sha256']:raise ValueError('incomplete/changed teacher')
    if cfg['adapter']!=p['initial_adapter'] or cfg['loaded_lora_sha256']!=p['initial_trainable_sha256'] or cfg['protocol_sha256']!=sha256(ART/'protocol.json'):
        raise ValueError('teacher model/protocol mismatch')
    items={r['question_id']:r for r in read_jsonl(PARENT_ART/'inputs.jsonl')}
    gold={r['question_id']:r for r in read_jsonl(p['labels'])}
    rows=read_jsonl(teacher/'raw.jsonl');raw={(r['question_id'],r['mode']):r for r in rows}
    if len(rows)!=2560 or set(raw)!={(q,m) for q in p['train_order'] for m in p['teacher_modes']}:
        raise ValueError('teacher denominator mismatch')
    provider=Replay(p);opps=[];datasets={arm:[] for arm in p['arms']}
    for qid in p['train_order']:
        item=items[qid];label=gold[qid]
        if item['split'] not in ('old_train','new_train') or not label['accepted'] or label['question_version']!=item['question_version']:
            raise ValueError('invalid train source')
        d=raw[qid,'C0_FORCED_ANSWER'];t=raw[qid,'FIXED'];tool=provider(item['image'],item['question'])
        expected_d=[first_turn(item['image'],item['question'],direct=True)]
        expected_t=tool_history(item['image'],item['question'],tool)
        for record,history in ((d,expected_d),(t,expected_t)):
            if record['image_sha256']!=item['image_sha256'] or record['question_version']!=item['question_version']:
                raise ValueError('teacher input identity')
            if len(record['turns'])!=1 or record['turns'][0]['history']!=history:raise ValueError('teacher history')
        if d['turns'][0]['raw']['forced_prefix']!=FORCED_PREFIX or t['turns'][0]['raw']['forced_prefix']!='':raise ValueError('teacher interface')
        for key in ('status','execution_key','execution_sha256','view_sha256'):
            if tool.get(key)!=t['tool'].get(key):raise ValueError('actual observation mismatch')
        op=classify(d['turns'][0]['raw']['text'],t['turns'][0]['raw']['text'],label['semantic_answer'],tool['status'])
        common={k:item[k] for k in ('question_id','pair_id','source_group','split','frame','image_sha256')}
        opps.append(dict(common,**op,gold=label['semantic_answer'],evidence_verified=False))
        target=dict(action='answer',semantic_answer=label['semantic_answer'])
        for arm in p['arms']:
            base=dict(common,label_origin=label['label_origin'],evidence_verified=False)
            datasets[arm].extend([
                dict(base,task='decision',call=op['call'],active=op['active'],weight=int(op['active']),
                    history=[first_turn(item['image'],item['question'])],
                    target=dict(action='locate') if arm=='Agent-v2' and op['call'] else target),
                dict(base,task='tool_answer',call=False,active=True,weight=1,history=expected_t,target=target)])
    out=ART/'dataset';out.mkdir(parents=True,exist_ok=False)
    write_jsonl(out/'opportunities.jsonl',opps)
    for arm,records in datasets.items():
        path=out/arm;path.mkdir();write_jsonl(path/'examples.jsonl',records)
        write_json(path/'opportunities.json',dict(examples_sha256=sha256(path/'examples.jsonl'),
            teacher_sha256=sha256(teacher/'raw.jsonl'),arm=arm,records=2560,
            active_records=sum(r['active'] for r in records),evidence_verified=False))
    summary=dict(status='complete',call_positives=sum(r['call'] for r in opps),
        direct_positives=sum(r['direct'] for r in opps),categories=dict(Counter(r['category'] for r in opps)),
        correctness_cross=dict(Counter(r['correctness_category'] for r in opps)),
        d_correct=sum(r['d_correct'] for r in opps),t_correct=sum(r['t_correct'] for r in opps),
        oracle_correct=sum(r['oracle_correct'] for r in opps),
        teacher_run=str(teacher),teacher_sha256=sha256(teacher/'raw.jsonl'),evidence_verified=False)
    write_json(out/'summary.json',summary)
    return summary
