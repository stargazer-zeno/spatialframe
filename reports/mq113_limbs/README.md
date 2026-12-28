# MQ113 · 沿肢体画标记，能更准确地识别动作侧吗？

**保留圆环。** 在 MirrorQA 369 道脚腿训练题上，把圆环改成沿肢体延伸的椭圆，4B 答对数不变，8B 少对 4 题。脚部的微小正向结果值得记录，腿部两个模型均少对 5 题。下轮优先复核姿态测量是否可靠，暂停改标记形状。

![三种标记的单侧示意和相对同批圆环的准确率变化](effects.svg)

[事前约定](protocol.md) · [几何覆盖](geometry.json) · [完整结果](results.json) · [复算与开销](check.json)

## 固定人和左右映射，只改变形状

以前移动过标记中心、重新找过候选。本次在同一个 RTMW 全图姿态上比较三种画法。F 沿用两侧中点圆环。E 用脚跟和脚趾均值，或膝盖和脚踝作两个焦点，O 将同一个椭圆绕中点旋转 90°。两侧按原中点的横坐标分别分配红蓝，再交换颜色。图上不显示关节、连线、解剖左右或选项。三种输入的提示词、视觉词元数和原图每侧两种描边的像素数逐题相同。图中黑点、线段仅用于解释。

按[原有覆盖规则](../mq31_chains/README.md)，245 道脚题有 168 道可画双环，124 道腿题有 83 道。其余 118 道全部沿用原图双序直答 D。369 道均来自已曝光训练集，涉及 285 个关联组，没有独立测试。姿态、人物归属与动作均未增加人工核验，保留 evidence_verified=false。

## 结果

每格为答对题数。L 是 [MQ101](../mq101_audit/README.md) 封存的历史双环读出，主比较使用本轮重跑的 F。所有方法均无缺答。

| 模型 | 范围 | D 原图 | L 历史圆环 | F 同批圆环 | E 沿肢体 | O 旋转 | F → E 改对 / 改错 | E − F 百分点 [95% 区间] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4B | 全部 369 | 183 | 235 | 233 | 233 | 228 | 26 / 26 | 0.00 [−3.84, 3.55] |
| 8B | 全部 369 | 197 | 231 | 230 | 226 | 224 | 14 / 18 | −1.08 [−4.29, 1.92] |
| 4B | 脚 245 | 121 | 145 | 144 | 149 | 147 | 19 / 14 | +2.04 [−2.48, 6.43] |
| 8B | 脚 245 | 128 | 148 | 147 | 148 | 143 | 10 / 9 | +0.41 [−3.43, 3.90] |
| 4B | 腿 124 | 62 | 90 | 89 | 84 | 81 | 7 / 12 | −4.03 [−10.57, 2.40] |
| 8B | 腿 124 | 69 | 83 | 83 | 78 | 81 | 4 / 9 | −4.03 [−9.76, 1.59] |

- **同样本比较。** 251 道可标记题的 F → E 为 173 → 173 和 164 → 160。118 道回退分别答对 60 和 66 道。E 比原图多对 50 和 29 道，原有 F 的提升已经达到 50 和 33 道。不能把原有收益归给椭圆。
- **方向对照。** E 相对 O 全量净增 5 和 2 题，分别为 +1.36 [−2.05, 4.76] 和 +0.54 [−2.97, 4.01] 个百分点。O 相对 F 已经少对 5 和 6 题。按关联组整组有放回重抽 10,000 次，种子 17。主比较和方向对照的区间均跨零，区间也未校正此前的反复探索。
- **重跑差异。** F 和 L 分别有 2 和 3 题读出不同，净少对 2 和 1 题。两次采集批处理条件有差异，尚未确定逐题漂移原因。8B 脚题的 E 与 L 都答对 148 道。当前 4B、8B 各自的首个 F 重复分数逐项一致。换色后两次独立判断一致的题数，F 为 172 / 159，E 为 146 / 174，O 为 164 / 171，分母均为 251。换色一致性也没有给出稳定排序。

## 诊断与限制

以下按 4B / 8B 列出 E 相对 F 的净增题数。各行相互重叠，均限可标记题。分层不用于选择画法。

| 几何条件 | 题数 | 净增 | 对应补集题数 | 补集净增 |
|---|---:|---:|---:|---:|
| 至少一侧半段长大于圆半径 | 199 | 0 / −4 | 52 | 0 / 0 |
| 有端点到中垂线的有符号距离非正 | 22 | +4 / −2 | 229 | −4 / −2 |
| 检测到多人 | 108 | −1 / −3 | 143 | +1 / −1 |
| E 或 O 的理论轮廓越界 | 28 | −3 / −2 | 223 | +3 / −2 |

脚题 E 越界 11 例，O 越界 27 例。腿题分别为 1 和 0 例。在两种椭圆都未越界的 223 题上，E 比 O 多对 6 和 1 题。等面积只约束原图描边像素，F 向内描边，E 和 O 按可见域内的焦距和残差排序。椭圆变长会改变线宽、连通性、遮挡位置和图像缩放后的显著程度。现有结果不能区分这些因素，也不能证明模型读懂了三维肢体方向。

**看过汇总后追加的稳健性检查。** 脚题两模型只共同改对 1 道，共同改错 4 道。逐次移除一个关联组，4B 脚题净增范围为 +3 至 +6，8B 为 0 至 +3，腿题均为 −6 至 −4。未越界的 141 道脚题净增 8 / 2，越界 27 道净增 −3 / −1。未越界的 82 道腿题仍净损 5 / 4。没有据此拼接选择器。下面给出逐题改动交叉计数，行是 4B、列是 8B，顺序均为改错、不变、改对，包含回退。

| 4B 变化 | 脚 · 8B 改错 | 脚 · 不变 | 脚 · 改对 | 腿 · 8B 改错 | 腿 · 不变 | 腿 · 改对 |
|---|---:|---:|---:|---:|---:|---:|
| 改错 | 4 | 9 | 1 | 3 | 9 | 0 |
| 不变 | 3 | 201 | 8 | 5 | 97 | 3 |
| 改对 | 2 | 16 | 1 | 1 | 5 | 1 |

## 对论文的含义

目前证据支持继续把动作选择和解剖侧映射分开研究。仅改变标记形状不足以支撑新贡献。历史上[监督双环](../mq65_second/README.md)为 245 / 231，[补候选与单侧组合](../mq66_recover/README.md)为 237 / 239。[MQ93](../mq93_measure/README.md) 的 609 题策略中，脚腿子集合计手写测量 M 为 246 / 252，四折学习 I 为 251 / 247。监督信息、回退和预算不同，列作强对照，不能直接归因。

**下一项可证伪假设**　如果同一个动作在全图和人物裁剪图中的几何排序相反，依赖单次测量可能误伤原本正确的视觉判断。先在旧档案中固定人物、左右对应和 [MQ72 测量](../mq72_program/README.md)，盲算两种观测的可匹配率、排序冲突、实际可改票数及关联组。若有可改变的决策，事前锁定“两次同意才用几何，冲突保留视觉”的规则，与原 M、等覆盖随机及单尺度大分差比较。两种尺度共享姿态模型。仅使用既有训练记录，后续泛化仍需独立来源。

## 文件索引与复现

以 66e1d62936fd 加本轮脚本为起点。依赖历史训练图及 MQ8、MQ16、MQ33、MQ91、MQ101 的本地运行根目录和模型父目录 MODELS。见 [MQ101 资料说明](../mq101_audit/sources.md)。源码和汇总在 Git 内，权重、逐图分数和旧档案须另行提供。

[构建输入](../../scripts/mq113_inputs.py)复核历史中点、像素及图文摘要，生成视图清单和几何汇总。[采集](../../scripts/mq113_capture.py)按题轮换三种画法，导出词元分数。[解码](../../scripts/mq113_decode.py)校验输入及重复试验，生成封存预测。[计分](../../scripts/mq113_score.py)仅接入 369 个训练键。[复算](../../scripts/mq113_audit.py)共用训练标签解析，用另一套对数差算法从原始分数核对 3,690 项决策和主比较改动数。[图](effects.svg)按汇总差值和区间绘制。[测试](../../tests/test_mq113_limbs.py)检查方向、像素预算、裁剪、冲突、换色、顺序和回退。

Qwen3.5-4B 版本 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a，Qwen3-VL-8B-Instruct 版本 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b。Python 3.10.22，NumPy 1.26.4，Pillow 12.3.0，Torch 2.6.0+cu124，Transformers 5.17.0，BF16、SDPA、seed 20261225。每模型新跑 251 × 3 × 2 = 1,506 个输入，加首题 F 两个重复。单策略逻辑预算为 502 个标记输入和复用的 236 个回退输入。单张 A100 80GB 顺序执行，加载后分别耗时 89.05 和 76.39 秒，峰值分配 8,981 / 16,973 MiB。不含先前姿态推理及历史直答成本。

在项目根目录使用新 RUN，先验证本机配置与一张空闲卡，设置 CUDA_VISIBLE_DEVICES 为其 GPU UUID。专项测试无需 GPU。

~~~bash
set -euo pipefail
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
mkdir "$RUN"
seal_pin() { sha256sum "$1/seal.json" | cut -d' ' -f1; }
python -B scripts/mq113_inputs.py "$MQ33" "$MQ91" "$RUN/views"
for key in q4 q8; do
  python -B scripts/mq113_capture.py "$key" "$MQ8" "$MODELS" "$RUN/views" "$(seal_pin "$RUN/views")" "$RUN/${key}_raw"
done
python -B scripts/mq113_decode.py "$MQ101" "$RUN" "$(seal_pin "$RUN/views")" "$(seal_pin "$RUN/q4_raw")" "$(seal_pin "$RUN/q8_raw")" "$RUN/blind"
sha256sum "$RUN/blind/seal.json" > "$RUN/blind.sha256"
python -B scripts/mq113_score.py "$MQ16" "$RUN/blind" "$(seal_pin "$RUN/blind")" "$RUN/results.json"
python -B scripts/mq113_audit.py "$MQ16" "$MQ101" "$RUN" "$(seal_pin "$RUN/blind")" "$RUN/results.json" "$RUN/check.json"
python -B -m unittest discover -s tests -p 'test_mq113*.py' -v
~~~

追加复核读取上述封存文件。

~~~bash
python -B - "$MQ16" "$RUN" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
import numpy as np
from mq113_score import seal, array, truth
source, run = map(Path, sys.argv[1:])
seal(run/"blind", (run/"blind.sha256").read_text().split()[0])
d = array(run/"blind/predictions.npz")
y = truth(source, d)
a, b = [(d[k+"E"] == y).astype(int) - (d[k+"F"] == y).astype(int) for k in ("q4", "q8")]
for part in ("foot", "leg"):
    keep = d["part"] == part
    print(part, np.bincount(3*a[keep]+b[keep]+4, minlength=9).reshape(3, 3))
    _, inv = np.unique(d["group"][keep], return_inverse=True)
    for v in (a[keep], b[keep]):
        net = v.sum() - np.bincount(inv, weights=v)
        print("leave one group out", len(net), int(net.min()), int(net.max()))
    for clip in (0, 1):
        take = keep & (d["h"] != 0) & ((d["clipE"] | d["clipO"]) == clip)
        print("clipped", clip, int(take.sum()), int(a[take].sum()), int(b[take].sum()))
PY
~~~
