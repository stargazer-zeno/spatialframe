# 文献与创新边界

核验日期：2026-09-20。以下是定向调研，并非穷尽的优先权证明。本文未复现外部论文成绩。

| 工作与官方来源 | 已有机制 | 本项目必须证明的区别 |
|---|---|---|
| [MirrorQA](https://aclanthology.org/2026.acl-long.1879/) | 身体侧别基准 | 作为数据来源，不将原benchmark贡献算入新方法 |
| [SpatialReasoner](https://arxiv.org/abs/2504.20024) | 显式3D表示连接感知和运算 | 非刚性身体的目标归属与身份绑定 |
| [GCA](https://arxiv.org/abs/2511.22659) | 参考系／目标约束和工具计算 | 身体身份不依赖刚性坐标变换；错误工具下的纠错能力 |
| [AlloEgo-VLM](https://arxiv.org/abs/2608.15605) | 双参考系数据、结构化空间描述、SFT | 同目标的解剖身份与二维位置分离，主动取得有效证据 |
| [TreeVGR](https://arxiv.org/abs/2507.07999) | 定位与推理的联合监督 | 不是仅增加目标框，需证明身体归属及身份的增量 |
| [EASE](https://arxiv.org/abs/2605.30912) | 证据区域监督多模态RL | 证据监督已有先例，本项目需公平信息量对照 |
| [ViGoRL](https://arxiv.org/abs/2505.23678) | 视觉坐标锚定的RL | grounding＋RL不足以单独形成创新 |
| [SVQA-R1](https://arxiv.org/abs/2506.01371) | 视图一致性奖励 | 两个合法参考系问题都正确，与简单输出一致不同 |
| [iVGR](https://arxiv.org/abs/2605.31096) | 定位能力向文本推理迁移，分析显式框代价 | 必须比较不输出框的强对照 |
| [MED工具效果分解](https://arxiv.org/abs/2602.01334) | 分解训练内在提升与工具带来的效果 | 同checkpoint开关工具，报告纠错与致错 |

技术来源：[Qwen3.5-4B模型卡](https://huggingface.co/Qwen/Qwen3.5-4B)、[MMPose](https://github.com/open-mmlab/mmpose)、[AP-10K关键点定义](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py)。动物部位覆盖和左右预测需本地独立校准。

投稿前更新近邻检索、检查公开代码与评测设置，并将每个主张链接到本项目具体实验。不能宣称“首次参考系Agent”或以SFT＋GRPO组合代替创新论证。

