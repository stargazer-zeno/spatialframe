"""Independently recount trajectory answers, class/pair transitions and costs.

Usage: conda run -n spatialframe python scripts/check_trajectory_results.py
--variant initial|policy|control --split calibration|dev. Reads compact raw and
accepted gold, with a separate JSON parser and integer counter; writes audit.json.
Does not import inference/report scoring helpers, repair outputs or evaluate CIs.
"""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
from mirrorframe.io import read_jsonl,sha256,write_json


def decode(text):
    def unique(pairs):
        out={}
        for key,value in pairs:
            if key in out:raise ValueError('duplicate key')
            out[key]=value
        return out
    return json.loads(text,object_pairs_hook=unique)


def semantic(text,state=False):
    try:
        value=decode(text)
        if not isinstance(value,dict) or set(value)!=({'state','semantic_answer'} if state else {'semantic_answer'}):
            raise ValueError('answer schema')
        if value['semantic_answer'] not in ('left','right','unknown'):raise ValueError('side')
        if state:
            s=value['state']
            if not isinstance(s,dict) or set(s)!={'frame','target_box','owner_box','body_identity'}:raise ValueError('state')
            if s['frame'] not in ('body','screen','unknown') or s['body_identity'] not in ('left','right','unknown'):
                raise ValueError('state category')
            for key in ('target_box','owner_box'):
                box=s[key]
                if box is not None and (not isinstance(box,list) or len(box)!=4 or
                        not all(isinstance(x,(int,float)) and math.isfinite(x) for x in box)):
                    raise ValueError('state coordinates')
        return value['semantic_answer']
    except (ValueError,TypeError,KeyError):return None


def outcome(row):
    turns=row['turns'];group=row['group'];called=group in ('ST','FIXED')
    if group=='DYNAMIC':
        try:value=decode(turns[0]['raw']['text'])
        except (ValueError,TypeError):value=None
        if value=={'action':'locate'}:
            called=True
            if len(turns)!=2:raise ValueError('missing actual tool answer')
            answer=semantic(turns[1]['raw']['text'],state=True)
        else:
            if len(turns)!=1:raise ValueError('unexpected extra turn')
            if isinstance(value,dict) and set(value)=={'action','semantic_answer'} and value['action']=='answer':
                answer=value['semantic_answer'] if value['semantic_answer'] in ('left','right','unknown') else None
            else:answer=None
    else:
        if group not in ('C0','ST','FIXED') or len(turns)!=1:raise ValueError('invalid static group')
        answer=semantic(turns[0]['raw']['text'],state=group!='C0')
    if row['semantic_answer']!=answer or (row['reason'] is None)!=(answer is not None):
        raise ValueError('raw/cached answer differs')
    if row['tool_invocations']!=int(called):raise ValueError('dispatch differs')
    return answer,called


def equal(actual,expected,label):
    if isinstance(expected,float):
        valid=math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-9)
    else:valid=actual==expected
    if not valid:raise ValueError(f'{label}: {actual!r} != {expected!r}')


def check_subset(gold,records,reported,tools):
    wanted={r['sample_id'] for r in gold};correct={};summary={}
    for group,all_rows in records.items():
        rows={sid:row for sid,row in all_rows.items() if sid in wanted}
        if set(rows)!=wanted:raise ValueError('missing prediction')
        answers={sid:outcome(row)[0] for sid,row in rows.items()}
        flags={r['sample_id']:int(answers[r['sample_id']]==r['semantic_answer']) for r in gold};correct[group]=flags
        pairs=defaultdict(list)
        for row in gold:pairs[row['pair_id']].append(flags[row['sample_id']])
        if any(len(v)!=2 for v in pairs.values()):raise ValueError('pair coverage')
        paired=sum(all(v) for v in pairs.values());total=sum(flags.values());m=reported['groups'][group]
        equal(m['n'],len(gold),'n');equal(m['accuracy'],total/len(gold),'accuracy')
        equal(m['pair_n'],len(pairs),'pair_n');equal(m['pair_accuracy'],paired/len(pairs),'pair_accuracy')
        statuses=Counter('format_failure' if a is None else 'unknown' if a=='unknown' else 'answered' for a in answers.values())
        for key in ('format_failure','unknown','answered'):equal(m['status_counts'].get(key,0),statuses[key],'status')
        for frame in ('body','screen'):
            subset=[r for r in gold if r['frame']==frame]
            equal(m['frames'][frame]['accuracy'],sum(flags[r['sample_id']] for r in subset)/len(subset),'frame accuracy')
            for side in ('left','right'):
                side_rows=[r for r in subset if r['semantic_answer']==side]
                recall=sum(flags[r['sample_id']] for r in side_rows)/len(side_rows)
                equal(reported['classes'][group][frame]['recall'][side],recall,'class recall')
        answer_time=0.;tool_time=0.;invocations=0;calls=0;failed=0
        for sid,row in rows.items():
            _,called=outcome(row);invocations+=called
            expected_tool=tools[sid] if called else None
            equal(row['tool_calls'],expected_tool['tool_calls'] if called else 0,'backend calls')
            equal(row['tool_seconds'],expected_tool['elapsed_seconds'] if called else 0,'backend time')
            equal(row['tool_status'],expected_tool['status'] if called else 'not_called','tool status')
            equal(row['answer_seconds'],sum(t['raw']['elapsed_seconds'] for t in row['turns']),'model time')
            answer_time+=row['answer_seconds'];tool_time+=row['tool_seconds'];calls+=row['tool_calls']
            failed+=called and expected_tool['status']=='unavailable'
            for key in ('input_tokens','visual_tokens','generated_tokens'):
                equal(row[key],sum(t['raw'][key] or 0 for t in row['turns']),key)
        for key in ('input_tokens','visual_tokens','generated_tokens'):
            equal(m['cost'][key]['total'],sum(row[key] for row in rows.values()),'reported '+key)
        for key,value in dict(answer_seconds=answer_time,tool_seconds=tool_time,component_seconds=answer_time+tool_time,
                              tool_invocations=invocations,backend_calls=calls,failed_tool_questions=failed).items():
            equal(m['pipeline_cost'][key],value,'reported '+key)
        summary[group]=dict(correct=total,pair_correct=paired,tool_invocations=invocations,backend_calls=calls,
                            format_failures=statuses['format_failure'])
    for name,comparison in reported['comparisons'].items():
        before,after=name.split('__');a=correct[before];b=correct[after]
        for subset,key in [(gold,None),*[( [r for r in gold if r['frame']==f],f) for f in ('body','screen')]]:
            target=comparison if key is None else comparison['frames'][key]
            fixed=sum(not a[r['sample_id']] and b[r['sample_id']] for r in subset)
            harmed=sum(a[r['sample_id']] and not b[r['sample_id']] for r in subset)
            equal(target['wrong_to_right'],fixed,'corrections');equal(target['right_to_wrong'],harmed,'harms')
            equal(target['net_accuracy_change'],(fixed-harmed)/len(subset),'net change')
        pairs=defaultdict(list)
        for row in gold:pairs[row['pair_id']].append(row['sample_id'])
        changes=Counter((all(a[sid] for sid in ids),all(b[sid] for sid in ids)) for ids in pairs.values())
        equal(comparison['pairs']['wrong_to_right'],changes[(False,True)],'pair corrections')
        equal(comparison['pairs']['right_to_wrong'],changes[(True,False)],'pair harms')
        equal(comparison['pairs']['net_accuracy_change'],(changes[(False,True)]-changes[(True,False)])/len(pairs),'pair net')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=['initial','policy','control'],required=True)
    parser.add_argument('--split',choices=['calibration','dev'],required=True);args=parser.parse_args()
    root=Path('artifacts/trajectory_sft_v1');out=root/('results_'+args.variant+'_'+args.split)
    if (out/'audit.json').exists():raise FileExistsError('preserve existing audit')
    report=json.loads((out/'metrics.json').read_text());verification=json.loads((out/'verification.json').read_text())
    main_rows=read_jsonl('data/annotations/assisted_reviewed_v3/pairs.jsonl')
    reserve=read_jsonl('data/annotations/assisted_reviewed_v3/reserve_pairs.jsonl')
    splits=dict(calibration=[r for r in reserve if r['split']=='train'],dev_old=[r for r in main_rows if r['split']=='dev'],dev_new=[r for r in reserve if r['split']=='dev'])
    splits['dev']=splits['dev_old']+splits['dev_new'];gold=splits[args.split]
    records={}
    for group in ('C0','ST','FIXED','DYNAMIC'):
        file=out/(group+'.jsonl')
        if sha256(file)!=verification['raw_sha256'][group]:raise ValueError('raw changed')
        rows=read_jsonl(file);indexed={r['sample_id']:r for r in rows}
        if len(rows)!=len(indexed) or set(indexed)!={r['sample_id'] for r in gold}:raise ValueError('coverage mismatch')
        if any(r['group']!=group for r in rows):raise ValueError('mixed groups')
        records[group]=indexed
    tool_index=json.loads(Path('artifacts/input_search_v1/tools_execution.json').read_text())
    tool_file=Path(tool_index['path'])/'tools.jsonl'
    if sha256(tool_file)!=tool_index['tools_sha256']:raise ValueError('tool raw changed')
    tools={r['sample_id']:r for r in read_jsonl(tool_file)}
    results=dict(all=check_subset(gold,records,report['all'],tools))
    if args.split=='dev':
        for split in ('dev_old','dev_new'):results[split]=check_subset(splits[split],records,report[split],tools)
    write_json(out/'audit.json',dict(status='passed',results=results,script_sha256=sha256(__file__),
        metrics_sha256=sha256(out/'metrics.json'),raw_sha256=verification['raw_sha256'],
        scope='Independent raw JSON parsing and integer/class/pair accuracy, transitions and component/token costs. Does not independently recompute bootstrap intervals.'))
    print(json.dumps(results,ensure_ascii=False))


if __name__=='__main__':main()
