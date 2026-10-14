# 辅助标签多任务SFT开发实验

用途：登记第4阶段训练与同输入评价，供续接和核查。使用方式：当前状态读progress，精确参数读artifacts/assisted_sft_v1/protocol.json；本文不把工程就绪当作训练收益。

本阶段使用assisted_reviewed_v3的320对train，保留80对dev。独立入口 `python -m mirrorframe.assisted_sft prepare|verify|train` 不改变正式证据trainer的双人独立来源门槛。来源保持machine_assisted_human_reviewed、evidence_verified=false。

每道训练问题产生两个任务：与既有C0/CR/CT相同提示的答案监督，以及明确请求frame、目标框、主体框、身体身份和答案的状态监督。标签只在assistant输出中，用户输入仅当前问题和图像；不输入文件名、配对答案或人工身份。来源按pair_id的SHA奇偶确定原图或审核框点叠图，同对两题和两任务使用同视图。匿名肩髋点不标身体左右。膝盖题的髋点识别仅扩展新训练渲染，不改旧评价入口。

固定首种子20260920，一轮1280条、micro batch1、累积8、160个优化步；bf16 LoRA r8/alpha16，语言注意力投影可训练，视觉编码器冻结，梯度检查点，学习率1e-4、warmup8步后线性衰减。仅监督assistant token，prefix逐token核验，非有限loss/梯度即失败。先独立8条smoke，正式训练从原模型重新起步；只使用最终checkpoint，不看dev选择超参。当前入口不支持训练恢复，失败运行完整保留，不能冒充无损resume。

评价固定C0原图／CR审核完整叠图／CT自动工具叠图三条件、同提示和64输出token／262144像素预算。直接复用已核验的旧32＋新增48对输入和自动定位结果，不重新运行工具。训练前结果可复用，但须核对每条raw、图像、提示、模型和协议身份。训练后同样独立推理160题×3，报告单题、body/screen、配对、纠错／致错、source-group bootstrap区间、格式失败及成本。

这是混合答案／状态监督与混合视图的整体SFT试验。没有答案单任务训练消融时，不能把改善单独归因于辅助状态；只跑一个种子，不作独立final或动态策略结论。后续轨迹SFT与条件性GRPO不包含在本次固定输入SFT交付内。

训练现已完成：正式run `20261014T143346Z_pengxingchen-91_assisted_sft_cbe09391` 正常exit0，160优化步／1280条任务（640答案＋640状态）、监督token68342，训练2734.23秒（不含模型初始化），平均样本loss0.4672，可训练参数3637248，峰值allocated GPU显存11197894656字节。独立训练核验全部通过，56个LoRA B矩阵非零，adapter有限且哈希一致。训练loss不等同dev准确率。最终adapter仅NAS保存，紧凑训练记录在artifacts/assisted_sft_v1/training，文件SHA在training.json；没有断点恢复支持。训练后评价正在进行；实际run与状态见progress和execution。前次预处理因旧锚点识别不含膝盖而失败，仅生成部分可重建PNG，日志与部分产物保存在artifacts/runs/20261014_assisted_sft_prepare_partial_pengxingchen-91，没有模型训练或dev输出。

运行顺序：训练完成后，`python scripts/check_assisted_sft.py training --run TRAIN_RUN`；`python -m mirrorframe.assisted_sft_eval run --run TRAIN_RUN`；`python -m mirrorframe.assisted_sft_eval report --run EVAL_RUN`；`python scripts/check_assisted_sft.py results`。训练验收检查1280条顺序、覆盖、监督token、有限loss和adapter非零更新；结果验收从raw独立计数单题、参考系、配对与纠错／致错。区间沿用既有source-group bootstrap，不宣称独立双实现复算。
