"""Audit frozen train queries and C0/ST opportunities without model inference.

Usage: conda run -n spatialframe python scripts/audit_tool_opportunities.py --out NEW_DIR
Inputs: accepted main train and frozen trajectory records; outputs hashed per-item
statistics and a prediction/gold-blind 40-source review packet. Human review stays
pending. Lexical flags and assisted-box agreement are not independent accuracy.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
from pathlib import Path
import random
import re
import socket
import subprocess
import time

from PIL import Image

from mirrorframe.fixed_tools import queries
from mirrorframe.geometry import iou
from mirrorframe.input_variants import parse
from mirrorframe.trajectory_tools import train_rows

ROOT = Path('artifacts/trajectory_sft_v1')
MAIN = Path('data/annotations/assisted_reviewed_v3/pairs.jsonl')
RESERVE = MAIN.with_name('reserve_pairs.jsonl')
SEED = 20261015


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def keyed(records):
    result = {r['sample_id']: r for r in records}
    if len(result) != len(records):
        raise ValueError('duplicate sample ID')
    return result


def flags(q):
    """Conservative lexical diagnostics, never a semantic correctness score."""
    target, owner = q['target_text'], q['owner_text']
    out = []
    if re.search(r'没有|未|不|没|非', target):
        out.append('target_negation_not_encoded')
    if '球拍' in target and 'racket' not in q['target_query']:
        out.append('racket_mapped_to_ball' if 'ball' in q['target_query'] else 'racket_omitted')
    if re.search(r'抬|举|放|伸|弯|交叉|撑|踩|迈|握|拿|持|抓|拎', target) and q['target_query'].strip(' .') in ('hand','arm','leg','foot'):
        out.append('action_reduced_to_part')
    if re.search(r'\d+号', owner):
        out.append('jersey_number_omitted')
    if re.search(r'红|蓝|绿|白|黑|黄|粉|灰|橙', owner) and 'wearing' not in q['owner_query']:
        out.append('owner_color_not_encoded')
    return sorted(out)


def summarize(records):
    counts = Counter(r['outcome'] for r in records)
    n = len(records)
    return dict(n=n, sources=len({r['source_group'] for r in records}), outcomes=dict(counts),
                C0_correct=sum(r['C0_correct'] for r in records),
                ST_correct=sum(r['ST_correct'] for r in records),
                net_correct=counts['correction']-counts['harm'],
                hindsight_union_correct=sum(r['C0_correct'] or r['ST_correct'] for r in records),
                eligible_locate=sum(r['eligible_locate'] for r in records),
                status=dict(Counter(r['tool_status'] for r in records)),
                flags=dict(Counter(f for r in records for f in r['query_flags'])),
                tool_calls=sum(r['tool_calls'] for r in records),
                historical_tool_seconds=sum(r['tool_seconds'] for r in records),
                target_iou_ge_05=sum(r['target_iou'] is not None and r['target_iou'] >= .5 for r in records),
                owner_iou_ge_05=sum(r['owner_iou'] is not None and r['owner_iou'] >= .5 for r in records),
                iou_denominator=sum(r['target_iou'] is not None for r in records))


def sample_sources(records, n=40):
    return random.Random(SEED).sample(sorted({r['source_group'] for r in records}), n)


def audit(gold, inputs, tools, direct, fixed, actions):
    g = keyed(gold)
    for group in (inputs, tools, direct, fixed, actions):
        if set(group) != set(g):
            raise ValueError('coverage differs from main train')
    result = []
    for sid, row in sorted(g.items()):
        if row['split'] != 'train' or row['evidence_verified'] is not False:
            raise ValueError('expected assisted train only')
        item, tool = inputs[sid], tools[sid]
        if item['question'] != row['question'] or item['image_sha256'] != tool['image_sha256']:
            raise ValueError('input identity mismatch')
        try:
            q = queries(item['question'])
        except ValueError:
            if tool.get('queries') is not None:
                raise ValueError('historical query differs')
            q = None
        if q is not None and q != tool.get('queries'):
            raise ValueError('historical query differs')
        answers = []
        for name, record in [('C0', direct[sid]), ('ST', fixed[sid])]:
            answer, reason = parse(record['raw']['text'], name)
            if (answer, reason) != (record['semantic_answer'], record['reason']):
                raise ValueError('raw/cached answer mismatch')
            answers.append(answer)
        a, b = [v == row['semantic_answer'] for v in answers]
        outcome = 'both_correct' if a and b else 'harm' if a else 'correction' if b else 'both_wrong'
        eligible = tool['status'] == 'ok' and b and not a
        if actions[sid]['target']['action'] != ('locate' if eligible else 'answer'):
            raise ValueError('frozen action disagrees')
        obs = tool['observations']
        result.append(dict(sample_id=sid, source_group=row['source_group'], frame=row['frame'],
            query=q, query_flags=flags(q) if q else ['query_parse_failure'],
            tool_status=tool['status'], C0_correct=a, ST_correct=b, outcome=outcome,
            eligible_locate=eligible, tool_calls=tool['tool_calls'], tool_seconds=tool['elapsed_seconds'],
            target_iou=iou(obs['target_box'], row['target_box']) if obs else None,
            owner_iou=iou(obs['subject_box'], row['owner_box']) if obs else None))
    return result


def blind_packet(gold, inputs, tools, selected):
    by_source = defaultdict(list)
    for row in gold:
        by_source[row['source_group']].append(row)
    packet = []
    for i, source in enumerate(selected, 1):
        row = next(r for r in by_source[source] if r['frame'] == 'body')
        sid = row['sample_id']
        with Image.open(Path('data/mirrorqa_dedup_v1/images')/row['image']) as im:
            width, height = im.size
        packet.append(dict(review_id=f'R{i:02}', sample_id=sid,
            image='../../../data/mirrorqa_dedup_v1/images/'+row['image'],
            image_sha256=inputs[sid]['image_sha256'], width=width, height=height, question=row['question'],
            queries=tools[sid].get('queries'), observations=tools[sid]['observations'],
            tool_status=tools[sid]['status'], human_review=None, evidence_verified=False))
    return packet


def review_html(packet):
    cards = []
    for r in packet:
        overlay = ''
        if r['observations']:
            shapes = []
            for key, color in [('subject_box', 'blue'), ('target_box', 'red')]:
                x1,y1,x2,y2 = r['observations'][key]
                shapes.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" fill="none" stroke="{color}" stroke-width="2"/>')
            for x,y in r['observations'].get('anonymous_anchors', []):
                shapes.append(f'<circle cx="{x}" cy="{y}" r="2" fill="yellow"/>')
            overlay = '<details><summary>显示实际工具坐标：红目标 / 蓝主体 / 黄锚点</summary><svg viewBox="0 0 '+str(r['width'])+' '+str(r['height'])+'"><image href="'+html.escape(r['image'],quote=True)+'" width="'+str(r['width'])+'" height="'+str(r['height'])+'"/>'+''.join(shapes)+'</svg></details>'
        cards.append('<article data-id="'+r['review_id']+'"><h2>'+r['review_id']+'</h2><p>'+html.escape(r['question'])+
            '</p><img loading="lazy" src="'+html.escape(r['image'], quote=True)+'"><pre>'+html.escape(json.dumps(dict(
                queries=r['queries'], observations=r['observations'], status=r['tool_status']),ensure_ascii=False,indent=2))+
            '</pre>'+overlay+'<label>查询是否保留题意 / 目标是否正确 / 主体是否正确 / 几何是否合理 / 歧义原因（未知可留空）<br><textarea rows="5"></textarea></label></article>')
    return '''<!doctype html><meta charset="utf-8"><title>40源图盲查</title>
<style>body{max-width:900px;margin:auto;font:18px sans-serif}article{border-top:1px solid #aaa;padding:20px}img{max-width:100%;max-height:500px}svg{max-height:500px;width:100%}pre{white-space:pre-wrap}textarea{width:100%}</style>
<h1>训练来源40图人工盲查</h1><p>仅显示原图、当前问题与实际工具记录；不显示gold、模型答案、抽样分类或纠错结果。仅有坐标不易判断时请记录未知，不推测。历史工具缺失保持不可用。未填写不算人工检查；本页不自动保存，离开前请导出。</p>
<label>审核人 <input id="reviewer"></label><button onclick="save()">导出填写记录</button>''' + ''.join(cards) + '''<script>
function save(){const reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('请填写审核人');return;}
const records=[...document.querySelectorAll('article')].map(a=>({review_id:a.dataset.id,notes:a.querySelector('textarea').value.trim()||null}));
const blob=new Blob([JSON.stringify({reviewer,reviewed_at:new Date().toISOString(),records},null,2)],{type:'application/json'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='query-audit-human-review.json';a.click();URL.revokeObjectURL(a.href);}
</script>'''


def build(out):
    training = read(ROOT/'training_protocol.json')
    protocol = read(ROOT/'tool_protocol.json')
    files = dict(main=MAIN, reserve=RESERVE, inputs=ROOT/'train_inputs.json',
        tools=ROOT/'tools_verified/tools.jsonl', C0=ROOT/'teacher_C0/raw.jsonl',
        ST=ROOT/'teacher_ST/raw.jsonl', policy=ROOT/'train_policy.jsonl')
    expected = dict(main=protocol['main_sha256'], reserve=protocol['reserve_sha256'],
        inputs=protocol['inputs_sha256'], tools=training['tools']['sha256'],
        C0=training['teachers']['C0']['sha256'], ST=training['teachers']['ST']['sha256'],
        policy=training['train_sha256'][str(files['policy'])])
    for name, file in files.items():
        if digest(file) != expected[name]:
            raise ValueError('frozen input hash mismatch: '+name)
    if digest('src/mirrorframe/fixed_tools.py') != protocol['source_sha256']['fixed_tools']:
        raise ValueError('audit must use historical query implementation')
    gold = train_rows(rows(MAIN), rows(RESERVE))
    if len(gold) != 640 or len({r['source_group'] for r in gold}) != 320:
        raise ValueError('expected 640 questions and 320 sources')
    inputs=keyed(read(files['inputs'])); tools=keyed(rows(files['tools']))
    records=audit(gold, inputs, tools, keyed(rows(files['C0'])), keyed(rows(files['ST'])),
                  keyed([r for r in rows(files['policy']) if r['task']=='decision']))
    selected=sample_sources(records)
    packet=blind_packet(gold,inputs,tools,selected)
    # Check all source pixels once; no model weights or generated tool images loaded.
    for row in gold:
        if row['frame']=='body':
            image=Path('data/mirrorqa_dedup_v1/images')/row['image']
            if digest(image)!=inputs[row['sample_id']]['image_sha256']:
                raise ValueError('source image mismatch')
    summary=dict(all=summarize(records), by_frame={f:summarize([r for r in records if r['frame']==f]) for f in ('body','screen')},
        by_flag={f:summarize([r for r in records if f in r['query_flags']]) for f in sorted({f for r in records for f in r['query_flags']})},
        by_status={s:summarize([r for r in records if r['tool_status']==s]) for s in ('ok','unavailable')},
        limitations=['train-only teacher diagnostics; teacher previously fitted on these sources',
                    'lexical flags are overlapping candidate losses, not human-verified semantic error rate',
                    'IoU is agreement with assisted labels, not independent locator accuracy',
                    'hindsight union uses gold, is not deployable, and ST differs from actual FIXED interface'],
        human_review_status='pending',human_review_completed=0,seed=SEED)
    pairs=defaultdict(list)
    for r in records:pairs[r['source_group']].append(r)
    if any(len(v)!=2 or {r['frame'] for r in v}!={'body','screen'} for v in pairs.values()):
        raise ValueError('incomplete pair')
    summary['teacher_cost']={name:dict(generated_tokens=sum(r['raw']['generated_tokens'] for r in rows(files[name])),
        historical_answer_seconds=sum(r['raw']['elapsed_seconds'] for r in rows(files[name]))) for name in ('C0','ST')}
    summary['pairs']=dict(n=len(pairs),C0=sum(all(r['C0_correct'] for r in v) for v in pairs.values()),
                          ST=sum(all(r['ST_correct'] for r in v) for v in pairs.values()),
                          hindsight_union=sum(all(r['C0_correct'] or r['ST_correct'] for r in v) for v in pairs.values()))
    out.mkdir(parents=True, exist_ok=False)
    def write(name,value):
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    write('summary.json',summary)
    (out/'queries.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    write('blind_review.json',packet)
    write('sampling.json',dict(seed=SEED,method='uniform sample of sorted unique main-train source groups',sources=selected))
    (out/'blind_review.html').write_text(review_html(packet))
    write('manifest.json',dict(name='query_opportunity_audit_v1',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        run_id=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+socket.gethostname()+'_query_audit',
        host=socket.gethostname(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        generator_sha256=digest(__file__),query_source_sha256=digest('src/mirrorframe/fixed_tools.py'),
        inputs={str(v):expected[k] for k,v in files.items()},model=training['model'],initial_adapter_sha256=training['initial_adapter_sha256'],
        outputs={p.name:digest(p) for p in sorted(out.iterdir())},evidence_verified=False,
        status='computational_audit_complete_human_review_pending',new_inference=False))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    build(parser.parse_args().out)
