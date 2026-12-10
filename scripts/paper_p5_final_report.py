"""Publish the P5 Chinese tables from a recounted machine-label blind evaluation.

Usage: RUN REPORT. Makes a compact protocol/audit and body accuracy chart.
Weights and the detailed raw tool and upload receipts remain in the NAS run.
"""
from pathlib import Path
import sys
import gzip
import json
import numpy as np
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
from paper_p5_final_run import PUBLIC,COLLECTION,ROOT
from paper_p5_final_score import bootstrap
from paper_p5_sources import load,store
from mirrorframe.io import sha256


def chart(path,series):
    im=Image.new('RGB',(1150,640),'white');draw=ImageDraw.Draw(im)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
    draw.text((55,28),'P5 body questions | original-order agreement with Gemini labels (%)',fill='black',font=font)
    for t in range(0,101,20):
        x=260+t*8
        draw.line((x,80,x,555),fill='#dddddd')
        draw.text((x-10,557),str(t),fill='#333333',font=font)
    for i,(arm,p4,p9) in enumerate(series):
        y=88+64*i
        draw.text((40,y+6),arm,font=font,fill='black')
        for off,p,color in [(0,p4,'#336a93'),(23,p9,'#bc6636')]:
            x=260+800*p
            draw.rectangle((260,y+off,x,y+off+17),fill=color)
            draw.text((x+4,y+off-3),f'{p*100:.1f}',fill=color,font=font)
    draw.text((260,602),'4B (blue)     9B (orange)     |     312 same-target photographs',font=font,fill='black')
    im.save(path)


def check_release_export(run, report):
    """Rebind every exported choice to the Gemini release and all blind prediction files."""
    reference = ROOT/'reports/paper_p5_gemini_only/pairs.json'
    audit = load(PUBLIC/'audit.json')
    if sha256(reference)!=audit['source_pairs']:
        raise ValueError('release label digest mismatch')
    labels = {}
    for pair in load(reference):
        for frame in ('body','screen'):
            r=pair[frame]
            index=r['options'].index(r['answer'])
            if chr(65+index)!=r['choice']:
                raise ValueError('semantic and slot references disagree')
            labels[r['id']]=(frame,pair['pair_id'],pair['family'],index)
    verified = {}
    for name,signature in load(run/'blind/seal.json')['files'].items():
        path=run/name
        if sha256(path)!=signature:
            raise ValueError('changed blind prediction file')
        verified[path.parent.name,path.stem]={r['id']:r for r in load(path)}
    seen=set()
    with gzip.open(report/'questions.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line)
            key=r['id'];identity=(r['size'],key)
            if identity in seen or labels[key]!=(r['frame'],r['pair'],r['family'],r['gold']):
                raise ValueError('exported reference disagrees with release')
            seen.add(identity)
            if set(r['seeds'])!={seed for size,seed in verified if size==r['size']}:
                raise ValueError('missing seed')
            for seed,values in r['seeds'].items():
                if values!=verified[r['size'],seed][key]:
                    raise ValueError('exported action or answer differs from blind seal')
    if len(seen)!=2*len(labels) or len(verified)!=6 or len(labels)!=624:
        raise ValueError('incomplete source export')
    return dict(semantic_labels=len(labels),blind_arm_seed_rows=3*len(seen),source=sha256(reference))


def absolute_intervals(report):
    """Reconstruct sample-wise accuracy before applying the source bootstrap."""
    by_frame = {}
    with gzip.open(report/'questions.jsonl.gz','rt') as stream:
        for line in stream:
            row = json.loads(line)
            by_frame.setdefault(row['size']+'/'+row['frame'],[]).append(row)
    result = {}
    for key,records in by_frame.items():
        ci = bootstrap([row['group'] for row in records])
        seeds = sorted(records[0]['seeds'])
        arms = records[0]['seeds'][seeds[0]]['predictions']
        intervals = result[key] = {}
        for arm in arms:
            entries = []
            for seed in seeds:
                slots = [r['seeds'][seed]['predictions'][arm] for r in records]
                entries.append([[z[0]==r['gold'], all(x==r['gold'] for x in z)] for z,r in zip(slots,records,strict=True)])
            values = np.array(entries)
            intervals[arm] = {metric:ci(values[:,:,i]) for i,metric in enumerate(('vanilla','circular'))}
    return result


def main_table(results, plan):
    sources = {name:ROOT/'reports'/name/'metrics.json' for name in
               ('paper_p1_baselines','paper_p3a_routing','paper_p4_scale_9b')}
    baseline = load(sources['paper_p1_baselines'])['test']['arms']
    route4 = load(sources['paper_p3a_routing'])['test']
    scale = load(sources['paper_p4_scale_9b'])['test']['arms']
    table = []
    for size in ('4B','9B'):
        routes = plan['routes'][size]
        matched = {label+' CE-budget':arms['CE-budget'] for label,arms in routes['rate_matched'].items()}
        for label,arm in [('Zero-shot','Base'),('SFT-Single','SFT-Single'),('SFT-Cyclic','SFT-Cyclic'),
                ('RO','RO'),('R-Marked','R-Marked'),('Init','Init'),('Always-Call','Always-Call'),
                ('Gemini Direct','Gemini Direct'),*routes['picks'].items(),*matched.items()]:
            if size=='4B':
                name = 'Gemini-3.8-flash' if arm=='Gemini Direct' else arm
                hist = baseline[name] if name in baseline else route4[name]
            else:
                name = {'Base':'Zero-shot','Gemini Direct':'Gemini'}.get(arm,arm)
                hist = scale[name]
            new = results[size]['body']['arms'][arm]
            table.append(dict(size=size,method=label,point=arm,
                official={k:hist[k]['mean'] for k in ('vanilla','circular')},
                p5={k:new[k]['accuracy'] for k in ('vanilla','circular')}))
    return dict(official_n=1107,p5_body_n=312,rows=table,source_sha256={k:sha256(v) for k,v in sources.items()})


def interpretation():
    return [
        '', '## 结果解读', '',
        '新来源身体题上，显式几何相对 R-Marked 的平均增益为 4B +3.63、9B +2.56 个百分点。4B 的 95% 区间下界为零，9B 区间跨零。两个增量均小于官方历史测试的 +16.89 和 +15.21 个百分点。',
        '按题型拆分，人体二选在 4B / 9B 上分别提高 6.53 / 4.23 个百分点；动物二选均持平，动物四选分别变化 −1.39 / 0.00 个百分点。数据支持人体题贡献了本批的净改善。题型构成、图源和参考答案的取得方式同时发生变化，无法从这次对比单独归因。',
        '画面题出现相反方向的变化。与 R-Marked 相比，两种规模的 Init 均降低了画面题正确率和同图两题全对率。冻结的融合规则会把解剖左右用于人体肢体题，配对结果显示这条规则在需要切换到画面左右时有明显局限。',
    ]


def publish(run,report):
    m=load(report/'metrics.json');r=m['results']
    assert load(report/'independent_recount.json')['source']==m['questions']==sha256(report/'questions.jsonl.gz')
    audit=load(PUBLIC/'audit.json')
    plan=load(COLLECTION/'method_freeze.json')
    store(report/'protocol.json',dict(release=load(run/'protocol.json'),metrics=plan['metrics'],routes=plan['routes'],
              bootstrap=m['bootstrap'],group_interpretation='233 approved metadata clusters',sources=audit['source_pairs']))
    checked_export=check_release_export(run,report)
    observations=load(run/'items.json');evidence=load(run/'evidence.json')
    availability=Counter(x['route'] for x in observations if x['observation'])
    store(report/'audit.json',dict(source_run=str(run),independent_export_binding=checked_export,method=sha256(COLLECTION/'method_freeze.json'),
        prediction_seal=sha256(run/'blind/seal.json'),api_seal=sha256(run/'direct/seal.json'),
        evidence=sha256(run/'evidence.json'),available_by_route=availability,unique_matches=sum(x['unique_match_option'] is not None for x in evidence),
        exported_questions=m['questions'],metadata_group_hash=audit['proposal_sha256']))
    arms=['Base','SFT-Single','SFT-Cyclic','RO','R-Marked','Init','Always-Call']
    chart(report/'body_accuracy.png',[(a,*[r[s]['body']['arms'][a]['vanilla']['accuracy'] for s in ('4B','9B')]) for a in arms])
    lines=['# P5 新来源同图盲测','',
        '312 张照片各有一道身体题和一道画面题。正文以身体题为主分母；画面题独立统计。全部分支先封存预测，再按 Gemini 3.8 Flash 的单模型标签一次计分。Gemini Direct 表示同模型的一致性。','',
        '图像与历史库完成精确和镜像近重复排查。233 个来源组按已批准的元数据规则聚合，事件独立性的证据限于可追溯的历史记录。P2 No-Go 后保留单流几何和 P3a 冻结路由。','',
        '## 身体题结果','','准确率为三种子均值。Circular 要求每个真实循环排列均答对。工具调用率按原始排列计算。','',
        '| 模型 | 分支 | Vanilla | Circular | 调用率 | Vanilla 逐种子答对数 |','|---|---|---:|---:|---:|---|']
    for size in ('4B','9B'):
        for name,entry in r[size]['body']['arms'].items():
            lines.append(f"| {size} | {name} | {entry['vanilla']['accuracy']:.2%} | {entry['circular']['accuracy']:.2%} | {entry['tool_call_rate']:.2%} | {entry['vanilla']['correct_by_seed']} |")
    intervals=absolute_intervals(report)
    store(report/'accuracy_intervals.json',dict(unit='percent',seed=20260920,draws=2000,intervals=intervals))
    table=main_table(r,plan)
    store(report/'main_table.json',table)
    lines+=['','## 官方历史测试与新来源身体题','','两列分别按各自的参考答案评分。官方历史测试曾用于开发。新来源采用单模型参考答案，题型比例和采样来源也发生了变化。','',
            '| 规模 | 分支 | 官方 1,107（Vanilla / Circular） | 新来源 312（Vanilla / Circular） |',
            '|---|---|---:|---:|']
    for row in table['rows']:
        values=[' / '.join(f"{row[split][k]:.2%}" for k in ('vanilla','circular')) for split in ('official','p5')]
        lines.append(f"| {row['size']} | {row['method']} | {values[0]} | {values[1]} |")
    lines+=['','各分支绝对准确率的 95% 来源聚类区间见 [区间明细](accuracy_intervals.json)。']
    lines+=['','## 显式几何与路由结果','']
    for size in ('4B','9B'):
        body=r[size]['body']
        for ref in ('R-Marked','SFT-Cyclic','Gemini Direct'):
            d=body['contrasts']['Init minus '+ref]['vanilla'];lo,hi=d['ci95_pp']
            lines.append(f"- {size} 的 Init 相对 {ref} 为 {d['delta_pp']:+.2f} 个百分点，来源配对 95% CI [{lo:+.2f}, {hi:+.2f}]。纠错 {d['fixed_by_seed']}，致错 {d['harmed_by_seed']}。")
        for label,pt in plan['routes'][size]['picks'].items():
            a=body['arms'][pt];init=body['arms']['Init']
            lines.append(f"- {size} {label}（{pt}）相对 Init 的准确率变化为 {(a['vanilla']['accuracy']-init['vanilla']['accuracy'])*100:+.2f} 个百分点，调用率变化为 {(a['tool_call_rate']-init['tool_call_rate'])*100:+.2f} 个百分点。")
    lines+=['','## 画面题与配对','','| 模型 | 方法 | 画面题 Vanilla | 同图两题均对 |','|---|---|---:|---:|']
    for size in ('4B','9B'):
        for name in ('SFT-Cyclic','R-Marked','Init'):
            lines.append(f"| {size} | {name} | {r[size]['screen']['arms'][name]['vanilla']['accuracy']:.2%} | {r[size]['pair_accuracy'][name]['vanilla']:.2%} |")
    resource=load(run/'api_resources.json')
    if resource['original_direct_seal']!=sha256(run/'direct/seal.json') or resource['upstream_evidence_seal']!=sha256(run/'evidence_seal.json'):
        raise ValueError('API cost receipts disagree with released run')
    store(report/'resources.json',resource)
    lines+=['','## 终评 API 用量','','按真实请求回执统计，包含重试。输入和输出 token 为服务端回传量。研究采集和机器标注的开销另见各自报告。','',
            '| 环节 | 请求尝试 | HTTP 200 | 带用量回执 | 输入 token | 输出 token | 返回模型 |',
            '|---|---:|---:|---:|---:|---:|---|']
    for stage,rec in resource['stages'].items():
        models=', '.join(rec['returned_models'])
        lines.append(f"| {stage} | {rec['requests']} | {rec['http_200']} | {rec['usage_receipts']} | {rec['prompt_tokens']:,} | {rec['completion_tokens']:,} | {models} |")
    lines+=['','各环节状态、图像和思考 token 明细见 [用量回执汇总](resources.json)。未取得可独立核验的美元账单。']
    lines+=['',f'624 条工具回执中有 {sum(availability.values())} 条产生可用标记图。工具失败保留在分母内。所有题型、工作点、逐种子转移及来源配对区间见 [metrics.json](metrics.json)，核验见 [独立复算](independent_recount.json)。','',
            '![双规模身体题准确率](body_accuracy.png)']
    lines.extend(interpretation())
    (report/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    publish(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
