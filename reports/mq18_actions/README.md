# MQ18 · 能否用公开动作标注教模型分清 MirrorQA 中的左右手

用途是判断 OakInk2 是否适合下一轮训练。先读[筛查方案](protocol.md)，按下方命令验证[汇总数值](summary.json)。2026-12-26 UTC。仅用训练元数据，无图像推理、模型训练或 MirrorQA 测试结果。

**判断**　先保留为小规模诊断候选。最严格的动作和物品名称配对最多可取 14 对不重用的序列，而且每一对都包含 hold。简单按动作猜侧别在未配平的严格组获得 84.79% 的分数。若直接让模型在此分布学习答案，无法判断它学会了辨认手，还是记住了某些动作多由哪只手做。

## 筛查结果

依据[官方动作与手部字段](https://github.com/oakink/OakInk2#dataset-format)，从 [TaMF 作者指定的训练划分](https://github.com/oakink/OakInk2-TaMF#train) 中读取 431 条序列。区间相交和部件回溯采用[官方工具的约定](https://github.com/oakink/OakInk2/blob/dev/src/oakink2_toolkit/dataset.py)。训练名单由路径匹配，其他序列不解析。

| 逐层保留条件 | 条目数 |
|---|---:|
| 原始动作条目 | 1,939 |
| 两手都有区间且相交 | 906 |
| 两手动作有定义且不同 | 757 |
| 每手恰好列出一个参与对象 | 554 |
| 物体根 ID 不同 | 341 |
| 根物体英文名称也不同，严格组 | 327 |
| 严格组中两手均非 hold | 26 |

554 段中有 24 段原对象 ID 相同，另有 189 段的两个 ID 虽不同，却指向同一根物体。不同根中再排除 14 段同名对象。严格组共 203 条序列、9 个目录后缀组。严格组按段计数，301/327 段含 hold。物体根指数据字典中的标识，不能据此证明跨场景实物独立。区间指参与某任务的时间，不能保证每帧都在接触、手可见或动作能从静态画面判定。

## 不看图能猜到多少

对每个左右手记录，用其他序列中同一键最常见的手侧猜答案。平票含未见键计半分。另将目录后缀相同的全部序列同时留出，该后缀未核实为独立受试者 ID。两种均为逐手计分，分母是 654 次，来自每段两手各一次，左右恰好均衡。这个对照直接读取标注中的动作或物名，属于诊断，不能与自然语言问答准确率比较。

| 严格组所用键 | 留一序列 | 留一后缀组 | 单目标可反转 | 双目标同时反转 | 双目标跨后缀 | 双目标同后缀 |
|---|---:|---:|---:|---:|---:|---:|
| 动作 | 554.5 / 654 = 84.79% | 84.02% | 40 | 25 | 25 | 20 |
| 物名 | 560.5 / 654 = 85.70% | 84.71% | 36 | 16 | 15 | 13 |
| 动作和物名 | 553 / 654 = 84.56% | 82.95% | 25 | 14 | 11 | 11 |

后四列各自为不重用序列的最大对数，不可相加。单目标要求一侧的键在另一序列出现于另一只手。双目标要求左右两个键完全对换。例如，第一段左手扶碗、右手搅拌，另一段需同时右手扶同名物体、左手做相同搅拌动作且参与对象名称相同。这里只演示条件。完整键能连出 129 条序列间的边，涉及 73 条序列，但最大匹配只有 14 对。去掉 hold 后，单看动作的双目标对照只剩 1 对，完整键下连单目标可反转的序列对都没有。放宽到最初 757 段，仅靠动作仍能得 81.18%，双目标反转上限 58 对。结果反映这一版精确匹配条件，未证明其他表述或数据也有同样限制。

## 对方法的影响

[MQ16](../mq16_body/README.md) 发现可从冻结特征读出答案，[MQ17](../mq17_identity/README.md) 未证实找对了手。下一步优先量化原始 MirrorQA 手题同题干、不同图、答案相反的覆盖和图像依赖。在有合适公开标注的样本上另测目标定位与身体归属。换题应跟随被问的手，换视角应保留同一只手的身份。冻结正式评测，不从左右答案倒推位置金标。OakInk2 仅在进一步核实关键帧可见和空间位置后，才考虑用作辅助诊断。当前不因本结果扩训。

## 复现

使用 Python 3.10.21 及 NetworkX 3.4.2。按 [OakInk2 官方说明](https://github.com/oakink/OakInk2)从 [OakInk-v2 固定版本](https://huggingface.co/datasets/kelvin34501/OakInk-v2/tree/21705616140d726607027e70d58b7837f442ffd8) 和 [TaMF 训练名单](https://github.com/oakink/OakInk2-TaMF/blob/4cb9c461b92c032715374bd252c7179c70a14bde/asset/split/train.txt) 获取。仅需约 21 MB，物件包只取目录 JSON。传输的 program 包含各划分，代码仅打开白名单训练成员。脚本逐文件校验固定 SHA-256，数据不随仓库再分发。

```bash
set -eu
D=$(mktemp -d)
BASE=https://huggingface.co/datasets/kelvin34501/OakInk-v2/resolve/21705616140d726607027e70d58b7837f442ffd8
curl -fsSL https://raw.githubusercontent.com/oakink/OakInk2-TaMF/4cb9c461b92c032715374bd252c7179c70a14bde/asset/split/train.txt -o "$D/train.txt"
curl -fsSL "$BASE/program.tar" -o "$D/program.tar"
curl -fsSL "$BASE/object_raw.tar" -o "$D/object_raw.tar"
curl -fsSL --range 167866368-169963519 --max-filesize 2097152 "$BASE/object_affordance.tar" -o "$D/end.bin"
python -B -I scripts/mq18_actions.py "$D" > "$D/replay.json"
cmp "$D/replay.json" reports/mq18_actions/summary.json
python -B -m unittest discover -s tests -p 'test_mq18_actions.py' -v
```

已两次运行，结果逐字节一致。另以独立的直接计票及整数规划核验严格组和去 hold 组的留序列分数、双目标边和最大匹配。未将这些事后验证当作独立评测。
