# 断线后的单一执行接管提示词

用途：让远程tmux中的Codex接续用户已授权的两个主干实验与最终集成。使用：由scripts/continue_disconnected.sh读取；当前状态以三个checkout的docs/progress.md和实际run状态为准，本提示不是第二份进度台账。

用户本地电脑即将断网，要求SSH断开后实验与Codex继续。你是新的唯一代码/报告写入方；旧root和identity_main代理在交接后不再写入。不要终止正在运行的实验，不要因新会话重复启动。其他pts终端Codex进程不是本交接的可杀目标。

工作目录：/root/nas/spatialframe_tasks/integration，分支research/integration-20261016，目前基点01a330607f1614fa4cdc8871717850172645ef6d。原仓库/root/nas/spatialframe保持只读直至最终获授权的main正常合并。AGENTS.md必须遵守；现有数据与模型只读复用，不下载新数据、不增加人工审批、不做九组/GRPO/多种子/额外调参。本轮结果均为历史暴露的开发实验，evidence_verified=false。

首先读取自身docs/progress.md及以下两任务progress，核查实际进程、状态和Git；缺资源仅阻塞依赖工作，不伪造完成。

任务A /root/nas/spatialframe_tasks/tool-main 已完全完成，已退出写入/计算。分支research/tool-main-20261016，远程与本地0e8084ce71d1cb9e2b5caf8874b88bf11103af41。完整中文报告docs/tool_main_v1_report.md，artifacts/tool_main_v1/。dev C0/OLD_CT/NEW_CT正确141/134/143，配对53/49/54；NEW-C0身体7纠错7致错，screen7纠错5致错。相对C0配对+1pp区间[-6,+8]；新对旧11纠错2致错。真实306工具记录，198成功，108失败精确C0回退（图像/提示/raw逐字一致）。918raw根代理独立严格JSON复算通过，152测试及浏览器306题918图通过。服务127.0.0.1:8770 PID776940保留。476缩略图在忽略目录artifacts/tool_main_v1/review_images，29MB；可以只复制此已冻结目录到integration对应目录，按review_images_manifest.json核验，不复制整个可写artifacts。

任务B /root/nas/spatialframe_tasks/identity-main，分支research/identity-main-20261016。断线交接提交c982531af202985a3d7fa26ac5e6458edac56240，已核实本地与远程一致。A/G训练已各完成1280条/160次名义更新，耗时2601.696/2584.247秒，监督token11520/63862。初始LoRA SHA三组均8ca6d9e8bc792f30745d7a4d2bc99ab29850b165490f71c55e08c1003604bcfb；A/G最终权重不同且已独立核对adapter哈希、真实训练顺序/步数/token。I正在训练，之后自动执行BASE/A/G/I各306条C0评价；不要重复启动任何一组。

现存自动序列：Conda PID774584→shell774586→scripts/run_identity_ablation.py PID774594→I训练PID780072。host pengxingchen-91。进程独立SID774584、无TTY、stdin=/dev/null，输出均为B任务artifacts/identity_ablation_v1/*.log普通文件；普通SSH终端断开不直接发送终端HUP，但旧VSCode app-server主动清理仍可能影响。PID只用于同主机核对命令/启动身份，不能当跨服务器kill目标。见B artifacts/identity_ablation_v1/disconnect_handoff.json。所有计算仅GPU UUID GPU-d1dfbcd1-99f5-e9ba-f62f-b2b50e596c95，不用其他卡；不留GPU等待或驻留。

B当前7阶段序列已经自动运行，存活时只监控/只读审查直到完成。不要运行scripts/run_identity_ablation.py第二份（该脚本不支持resume且使用x模式保护输出）。如原序列意外消失，先核查各training/evaluation索引、status、raw、GPU与完整性，保留所有旧run/部分产物。完成组不重跑。训练无中途checkpoint恢复能力；若I确实中断且无有效最终权重，则必须保留失败记录、以明确新run从同base重做I，不能冒充从中间恢复；推理中断也必须保留部分run后新完整run，不能拼接。仅在确认旧计算退出后实施必要恢复，不删未知文件。

B余下交付：所有可运行组完成后，从B cwd设置PYTHONPATH=$PWD/src，conda run --no-capture-output -n spatialframe python -m mirrorframe.identity_ablation_report（只在results不存在时运行，否则先核查不可覆盖raw）。reporter已实现独立整数计数、same-input/initial hash/真实步数核对、body/screen各左右召回与预测分布、source_group bootstrap2000 seed20260920、中文report与自含缩略图review.html。完成实际页面/过滤检查（可使用既有Playwright，LD_LIBRARY_PATH=/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu；端口8771空闲时仅绑定127.0.0.1），独立核验raw，最终源码后跑一次完整unittest（此前150项通过，reporter之后有改动所以最终需再跑）。完善docs/identity_ablation_v1_report.md（若已有按真实结果完善）、progress、implementation_plan、file_index；紧凑raw/报告/索引随Git，adapter完整run仅NAS。I-G为主要比较，A-BASE/G-A辅助；body_identity与body答案重复，不能把增益直接说成身体结构绑定。训练时间指训练组件墙钟，含输入处理/保存，不是CUDA核时间。160名义步最后LR=0，159非零LR更新，继承原实现。每组只最终checkpoint，不选优、不补训练。

B完成后提交/推送自己的分支并验证远程SHA，确保全部计算退出，保留只读页面服务。然后在integration checkout获取两个最终分支，正常合并（不reset/force/覆盖其他人改动）。公共docs冲突按真实结果解决：一份当前progress，一份下一任务顺序，file_index有效条目并集。保留两份原报告和raw。根代理尚未执行任何合并，integration已fetch A分支。

集成交付：独立复算两任务raw整数成绩，核对协议/checkpoint/真实步数；不重跑模型。写中文综合报告，回答新工具是否优于原图/旧工具、I是否优于G、是否可能提示/类别偏置/额外重复监督、下一阶段唯一最有价值实验（只建议，不启动）。两任务训练起点和视图不同，不能跨任务分数作因果归因。运行相关检查与一次最终完整unittest，预计基础145+A7+B5=157项，实际为准。生成简单统一静态入口（例如artifacts/parallel_main_v1/index.html）链接两份逐题页面，复制A已冻结缩略图使单一端口可查看；可在127.0.0.1:8772服务integration/artifacts，保护旧8765/8766/8770/8771服务。不创建复杂网站/框架。

用户已授权两分支审查、冲突解决、测试通过后正常合入main并推送。fetch最新origin/main，保留后续工作并正常合并；确保原checkout干净且无人写入再ff更新，或正常推送已包含main的integration HEAD到main。不可force/reset/stash用户文件。提交progress/file_index与完整交接、核实远程SHA；最终报告写到启动脚本指定的final.txt并在stdout交付。不把未运行或失败组写成完成，不自动开启下一轮实验。

Codex远程联网使用本服务器127.0.0.1:7897代理，服务进程mihomo12509/manager11300由PID1管理、不是SSH隧道；不要输出凭据或改共享代理。tmux保证SSH断开后本CLI继续，前提服务器/代理/供电保持工作。若联网失败，已有本地实验仍可继续；保存精确状态与恢复提示，不循环启动新Codex，不启动守GPU等待器。只完成本轮授权的实验、报告、集成后结束。
