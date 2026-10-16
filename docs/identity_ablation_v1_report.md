# 原图身份字段监督消融：完整开发结果

用途：交付既有语料上的BASE/A/G/I单种子对照，判断额外身份字段是否优于普通grounding监督。使用：结合[完整分项表](../artifacts/identity_ablation_v1/results/report.md)、[指标](../artifacts/identity_ablation_v1/results/metrics.json)、[逐题页面](../artifacts/identity_ablation_v1/results/review.html)与[协议](../artifacts/identity_ablation_v1/protocol.json)核验。

## 主要结论

**I没有超过G：dev均为144/200题、53/100对。** I−G为4纠错、4致错，单题净变化0pp，95%源图bootstrap区间[-2.5,+2.5]pp；配对净变化0pp，区间[-5,+5]pp。没有达到预先提出的配对+5pp候选门槛，不扩多种子或追加训练。

A相对BASE有明显开发收益，但不能归因于身份监督。A为142题、55对；G和I虽各多对2题，配对反而少2对。完整保留这个结果，不按dev重新选checkpoint。校准I比G多4题、4对，未在dev复现，不能以校准替换主比较。

## 条件与实际结果

三组从原始Qwen3.5-4B同一固定revision独立初始化LoRA，不从旧SFT或smoke权重接续。320对训练只用原图，固定1280条训练顺序、每题两个slot；A为两次答案，G为答案加几何状态，I在G的状态中增加body_identity。四组评价均为原图、相同C0提示、相同图像预算和解码；模型输入不含gold、配对答案、文件名或选项。

|划分|BASE正确/配对|A正确/配对|G正确/配对|I正确/配对|
|---|---:|---:|---:|---:|
|校准106题/53对|50/10|76/30|74/27|78/31|
|原dev 160题/80对|83/19|113/44|115/43|115/43|
|备用dev 40题/20对|20/7|29/11|29/10|29/10|
|合并dev 200题/100对|103/26|142/55|144/53|144/53|

|dev条件|body正确/100|screen正确/100|body左召回|body右召回|screen左召回|screen右召回|
|---|---:|---:|---:|---:|---:|---:|
|BASE|46|57|1/52|45/48|26/56|31/44|
|A|62|80|28/52|34/48|50/56|30/44|
|G|63|81|24/52|39/48|51/56|30/44|
|I|64|80|28/52|36/48|50/56|30/44|

BASE在校准有1条、dev有3条严格格式失败，全部计错；A/G/I均无格式失败，四组无unknown。不能把BASE的格式修复与侧别能力改善混为一谈。

|dev比较|纠错/致错|单题变化及95%区间(pp)|配对变化及95%区间(pp)|
|---|---:|---:|---:|
|A−BASE|61/22|+19.5 [10.5,28]|+29 [17,41]|
|G−A|9/7|+1 [-3.5,5.5]|−2 [-8,4]|
|I−G（主比较）|4/4|0 [-2.5,2.5]|0 [-5,5]|

区间按source_group聚类配对bootstrap 2000次、seed20260920，属探索性开发区间。原dev和备用dev均有历史暴露；辅助标注来源与evidence_verified=false不变。

## 类别偏置与重复监督

BASE在100道body题中预测right 96次、left 1次、格式失败3次；A/G/I的right次数为58/67/60，left为42/33/40。I相对G的body左召回从24/52变为28/52，右召回从39/48降为36/48；body仅净增1题（4纠错、3致错），screen少1题（0纠错、1致错）。这是类别间重新分配，尚不能证明稳定身份推理改善。screen预测left次数BASE/A/G/I分别39/64/65/64，完整分布保存在metrics.json。

训练body身份字段与答案320/320相同；screen身份字段与答案114/320相同。训练身份左右为152/168，screen答案左右162/158，未出现极端标签不平衡，但这不能排除学习到提示或类别先验。I−G同时改变训练指令、输出字段和监督token数；即使出现收益，也不能单凭此设计区分身体结构绑定、重复答案监督与格式效应。评价提示完全相同可排除评价时提示变更，却不能排除训练提示的影响。

## 训练与成本核验

|组|训练组件墙钟秒|监督token|用户前缀token|视觉token|
|---|---:|---:|---:|---:|
|A|2601.696|11520|705756|227800|
|G|2584.247|63862|537436|227800|
|I|2539.298|68342|545756|227800|

每组1280 microsteps、160名义optimizer更新；继承调度最后一步LR=0，159次非零学习率更新。仅最终checkpoint，无中途恢复或选优。训练时间含输入处理和保存，是组件墙钟而非CUDA核时间；不同运行耗时不能解释为等计算或方法速度优势。视觉token已包含在前缀中，完整处理token为前缀加监督。

三组初始LoRA哈希均为`8ca6d9e8bc792f30745d7a4d2bc99ab29850b165490f71c55e08c1003604bcfb`；最终参数哈希各不相同，adapter文件哈希、实际sample/slot顺序、逐步计数与token累计均独立核验通过，见[独立审计](../artifacts/identity_ablation_v1/results/independent_audit.json)和[run索引](../artifacts/identity_ablation_v1/results/run_index.json)。没有再次加载模型重跑。

## 交付和后续

- 七阶段原序列全部returncode=0，三训练、四评价完整；断线后未重启任何组，未发生中断恢复。训练/推理/序列进程已在pengxingchen-91确认退出，GPU UUID `GPU-d1dfbcd1-99f5-e9ba-f62f-b2b50e596c95`无本任务计算或等待器。
- 最终150项unittest通过（33.883秒），见[日志](../artifacts/identity_ablation_v1/tests_delivery.log)。实际Chromium检查306题/306图、改善10/退化6/不变290（校准和dev合计）、raw展开通过，无页面错误；[浏览器记录](../artifacts/identity_ablation_v1/results/browser.json)与截图保存。只读服务`127.0.0.1:8771`，PID786831；未验证客户端SSH转发。
- 分支research/identity-main-20261016，接管源码提交c982531；冻结runner基点01a3306加protocol源码SHA和各run/source_snapshot是实际推理身份，不能把后续文档提交当推理源码。最终推送SHA在交付消息核实。
- 完整训练/评价run与adapter仅在`/root/nas/spatialframe_tasks/identity-main/artifacts/runs/`；精确路径/哈希见run_index.json。紧凑raw、steps、协议、指标、内嵌缩略图HTML与报告随Git；模型继续复用NAS固定revision，无新下载。内嵌缩略图用于核验，不产生独立证据。
- 下一动作仅与工具主干分支审查集成；后续实验只提出建议，不启动。优先考虑能区分身份内容与重复监督的匹配对照，并在新来源冻结评价；本轮不执行新来源采集、多种子、九组、GRPO或额外调参。

复核入口：从本checkout运行`PYTHONPATH=$PWD/src conda run -n spatialframe python -m unittest discover -s tests -v`。报告已存在，不能再次运行reporter覆盖；独立审计脚本在集成分支`scripts/check_parallel_main.py`，只读检查现有raw与NAS权重。
