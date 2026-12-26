# MQ18 · MirrorQA 的双手动作监督是否可用

用途为训练前的数据可辨识性检查。只统计 [OakInk2](https://github.com/oakink/OakInk2#dataset-format) 作者 [TaMF 训练名单](https://github.com/oakink/OakInk2-TaMF/blob/4cb9c461b92c032715374bd252c7179c70a14bde/asset/split/train.txt) 的公开已有标注。读本页确定问题，运行方式见 [报告](README.md)。制定时已看数据字典、训练名单、动作词表、少数样例和文件结构，尚未查看筛后计数。它是描述性筛查，不是独立测试。

## 对 MirrorQA 的要求

一张图上问两只手分别在做的事，模型应随问题换手。另一张图上同样的动作由另一侧手完成时，模型须改变左右答案。若不看图仅凭动词即可预测，增益不能证明模型认对了手。不构造新问答，不把任务区间当作逐帧接触或可见性真值。

1. 对每个官方 program 条目，两手区间按[工具包](https://github.com/oakink/OakInk2/blob/dev/src/oakink2_toolkit/dataset.py#L191-L219)取左闭右开交集。只保留有重叠且两手动作有定义、不同的条目，含 hold，另报去掉任一侧 hold 的敏感性分析。不按帧重复计数。
2. 逐层要求每手恰有一个对象，按[部件树](https://github.com/oakink/OakInk2/blob/dev/src/oakink2_toolkit/dataset.py#L88-L100)回溯且两手对应不同根实例。另报仅有同一根的排除量。严格组再排同名根，使用官方未改写的英文根名，避免一个物体的两个零件被当作两个物体。实例不同仍不能证明画面无歧义。
3. 每段计左、右各一次。用其他序列的同一动作多数侧预测留出序列，平票和未知各计半分。另看物名、动作加物名。按目录后缀整组留出复核，未确认含义前只称分组。只有同一个键在不同序列中确实出现相反侧别，才有跨序列换手证据。报单目标、同段两目标一起反转的覆盖，并分开统计跨后缀和同后缀。可配对数量用不重用序列的最大不相交配对，不把共享序列当独立复制。
4. 即使有动作反转，若控制物体后两目标无法同时反转，就不能仅靠这些条目构成完整的动作与物体双重对照。可否筛查与是否值得微调分别判断。没有可复核的视觉定位与可见性，不据此启动微调，也不评估 MirrorQA 测试集。

输入是 [OakInk-v2 固定版本](https://huggingface.co/datasets/kelvin34501/OakInk-v2/tree/21705616140d726607027e70d58b7837f442ffd8) 的 program、object_raw 和 object_affordance 的末尾 2 MiB。除训练白名单内的 program_info 外只读公共字典。对照 [MQ17 的不可辨识性分析](../mq17_identity/identifiability.md)理解本轮为何不以模型给出的左右反推其找对目标。
