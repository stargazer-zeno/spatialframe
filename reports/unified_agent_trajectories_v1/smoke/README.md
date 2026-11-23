# 统一 Agent 训练轨迹交付

用途：读取本阶段生成的训练输入、示范、困难题和逐题核验记录。

范围 smoke，共 12 题；SFT 示范 10 条，困难题 3 道。

|类型|题数|工具可用|直答正确|工具后正确|纠错|致错|教师调用|有效终答|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| animal2 | 4 | 4 | 4 | 3 | 0 | 1 | 0 | 4 |
| animal4 | 4 | 3 | 2 | 2 | 0 | 0 | 0 | 4 |
| human2 | 4 | 3 | 4 | 4 | 0 | 0 | 0 | 4 |

实际 API 尝试 42 次，返回用量合计 238832 tokens，金额缺少账单。按小批样本均值外推时三类占比与全量不同，估算只作参考。

inputs.jsonl.gz 提供原始输入与条件观察及裁剪框；demos.jsonl.gz 和 hard.jsonl.gz 为训练监督，按 ID 联结。工具图仅在请求后提供。ledger.jsonl.gz 保存处置、教师及学生逐题结果。失败项和技术错误详见 NAS 的 results/ 与 items/。

运行目录 /root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/unified_traj_20261123T053423Z_pengxingchen-91。本阶段未训练模型。

教师全部选择了直答。另用两个程序指定的调用独立测试 Gemini 的第二步：真实标记图与真实不可用回退各 1 题，均返回合法选项，见 forced_smoke.json。两项额外功能测试不计入自主调用率或小批成本。
