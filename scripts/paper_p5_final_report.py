"""Publish the P5 Chinese tables from a recounted machine-label blind evaluation.

Usage: RUN REPORT. Makes a compact protocol/audit and body accuracy chart.
Weights and the detailed raw tool and upload receipts remain in the NAS run.
"""
from pathlib import Path
import sys
import json
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
from paper_p5_final_run import PUBLIC,COLLECTION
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


def publish(run,report):
    m=load(report/'metrics.json');r=m['results']
    assert load(report/'independent_recount.json')['source']==m['questions']==sha256(report/'questions.jsonl.gz')
    audit=load(PUBLIC/'audit.json')
    plan=load(COLLECTION/'method_freeze.json')
    store(report/'protocol.json',dict(release=load(run/'protocol.json'),metrics=plan['metrics'],routes=plan['routes'],
              bootstrap=m['bootstrap'],group_interpretation='233 approved metadata clusters',sources=audit['source_pairs']))
    observations=load(run/'items.json');evidence=load(run/'evidence.json')
    availability=Counter(x['route'] for x in observations if x['observation'])
    store(report/'audit.json',dict(source_run=str(run),method=sha256(COLLECTION/'method_freeze.json'),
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
    lines+=['',f'624 条工具回执中有 {sum(availability.values())} 条产生可用标记图。工具失败保留在分母内。所有题型、工作点、逐种子转移及来源配对区间见 [metrics.json](metrics.json)，核验见 [独立复算](independent_recount.json)。','',
            '![双规模身体题准确率](body_accuracy.png)']
    (report/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    publish(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
