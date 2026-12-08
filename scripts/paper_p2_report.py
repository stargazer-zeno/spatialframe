"""Render the audited P2 training gate in Chinese. Usage: REPORT_DIR.

Reads aggregate metrics, per-question devicetime, protocol and independent recount.
Writes the decision, error attribution, cost and reproducibility links to README.
"""
import gzip
import json
from pathlib import Path
import sys
from paper_p2_evidence import read


def publish(out):
    m=read(out/'metrics.json')
    audit=read(out/'independent_recount.json')
    assert audit['status']=='passed' and audit['decision']==m['gate']['decision']
    with gzip.open(out/'questions.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
    gate=m['gate']
    seeds=list(m['per_seed'])
    lines=['# P2 双流证据与五折训练门禁','',
        '用途：复核冻结训练集的折外选择增益、错误转换和实测开销，以决定是否值得训练回答器。','',
        f"**{gate['decision']}**。三个种子各覆盖 {m['n']:,} 题，合计 {audit['seed_questions']:,} 条种子逐题判定。每个种子的平均折外净纠错为 {gate['mean_net']:+.2f} 题，重点子集并集贡献 {gate['focus_mean_net']:+.2f} 题。通过条件为平均至少 +30 题且超过一半净改善来自 called_fallback 或 animal4。",'',
        'Init、双流和折外指标采用全循环概率对齐融合，Vanilla 取原序结果，Circular 要求所有外层排列均正确。附表另列各次物理前向直接读单字母的敏感性。三个上游 SFT 曾在这批训练题上训练，来源留出只隔离本轮门控拟合，结论限于训练门禁。','',
        '| 门控指标 | 相对 Init 平均增益 | 来源配对 95% CI |','|---|---:|---:|']
    for name,v in m['paired'].items():
        ci=v['ci95']
        lines.append(f"| {name} | {100*v['accuracy_delta']:+.2f} pp | [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] pp |")
    lines+=['','## 五折 Go/No-Go 审计','','按 source_group 固定分折，各种子分别在其余四折的适用样本拟合固定惩罚的岭回归。门控只使用原图先验、题型、工具数值和冲突标记。门槛、特征和分折在评分前固定。','','| 留出折 | 题数 | 来源组 | 折外净纠错（三种子） |','|---|---:|---:|---|']
    for f in gate['folds']:lines.append(f"| {f['fold']+1} | {f['questions']} | {f['groups']} | "+' / '.join(map(str,f['net']))+' |')
    lines+=['','## 全分母与重点子集','','以下均按 20261125、20261126、20261127 顺序。直接采用统计双流在适用题上的实际纠错与致错，oracle 为有答案时每题择优的理论上限，OOF 为来源留出门控的可实现估计。子集之间有重叠。','',
        '| 子集 | 决策 | 题数 | Init 答对 | Vanilla 答对 | 错→对 | 对→错 | 净纠错 | Circular 答对 |','|---|---|---|---|---|---|---|---|---|']
    for sub in ('all','called_fallback','missing','animal4','focus'):
        for arm,label in [('new','直接采用'),('oracle','oracle'),('oof','OOF')]:
            t=[m['per_seed'][s][sub][arm] for s in seeds]
            fields=[' / '.join(str(v['vanilla'][k]) for v in t) for k in ('n','init','correct','fixed','harmed','net')]
            lines.append('| '+' | '.join([sub,label,*fields,' / '.join(str(v['circular']['correct']) for v in t)])+' |')
    lines+=['','missing 表示该种子的 side 与 match 均缺失，called_fallback 进一步要求 Init 已路由。focus 是 called_fallback 与 animal4 的并集。','',
            '## 按物理排列直接读出的敏感性','','| 种子 | 双流直接读出 Vanilla / Circular | 沿用主门控后 Vanilla / Circular |','|---|---|---|']
    for s in seeds:
        v=m['physical_order_sensitivity'][s]
        lines.append(f"| {s} | "+' | '.join(f"{v[k]['vanilla']} / {v[k]['circular']}" for k in ('physical_candidate','oof_physical'))+' |')
    lines+=['','## 双流证据与实测成本','',
        'Stream A 来自机器工具回执。人物使用目标框、左右关节距离、肩轴与包络支持差，动物使用目标框和足端距离排序。无框或无点时显式标记不确定，保留已有坐标；缺框时无法产生目标特写。Stream B 按目标宽高在四边各扩 35%，裁至原图边界，每个输入视图独立限制为 262,144 像素。','',
        f"三种子合计 {sum(r['eligible'] for r in rows):,} 次符合新读出条件，{sum(r['has_zoom'] for r in rows):,} 次有真实扩框特写，折外门控实际采纳 {sum(r['adopt'] for r in rows):,} 次。",'',
        '基准为同一 GPU 的原图全部循环读出，每题排列合批，适用题交替先测原图或新输入。CUDA 时间含模型前向。峰值显存为 PyTorch 实际分配量。未触发时增耗记零。这里复用历史工具几何，不含原始采集或服务等待。','',
        '| 指标（每种子每题，含所有排列） | 原图平均 | 双流平均 | 平均增量 |','|---|---:|---:|---:|']
    for k,label,scale in [('visual_tokens','视觉 token',1),('input_tokens','总输入 token',1),('gpu_ms','GPU 毫秒',1),('peak_allocated_bytes','峰值显存 MiB',1048576)]:
        v=m['cost'][k]
        lines.append(f"| {label} | {v['original_mean']/scale:.2f} | {v['dual_mean']/scale:.2f} | {v['mean_delta']/scale:+.2f} |")
    lines+=['', ('本门禁支持将 P3a 与条件性 P3b 列为后续候选，等待确认。' if gate['decision']=='Go' else '本门禁未达到回答器训练条件。按计划后续仅建议 P3a 成本感知路由实验，等待确认。'),'',
        '## 复算入口','',
        '[指标](metrics.json) · [五折门控参数](gate_models.json) · [逐题记录](questions.jsonl.gz) · [机器几何特征](geometry.jsonl.gz) · [输入与权重指纹](audit.json) · [独立复算](independent_recount.json)','',
        '从仓库根目录在 spatialframe 环境使用以下命令复算。运行目录另存全部物理 logits、逐题资源用量和哈希。','',
        '~~~sh',f"RUN='{read(out/'audit.json')['run']}'",'export PYTHONPATH=src',
        'python scripts/paper_p2_gate.py "$RUN" /tmp/paper_p2_recount',
        'python scripts/paper_p2_recount.py "$RUN" /tmp/paper_p2_recount','~~~','']
    (out/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':publish(Path(sys.argv[1]))
