# 单次 V3 Pipeline 运行手册

用途：说明本轮独立checkout中的实际入口、资源与恢复边界。使用：在本checkout根执行；最新状态见[progress](progress.md)，方法见[方法定义](method_pipeline_v1.md)。不重复已完成历史SFT，不自动下载模型。

当前任务目录 `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支 `research/visual-agent-rl-v1-20261024`；上阶段资源只读映射在 `artifacts/visual_agent_rl_v1/protocol.json`。Agent adapter由上阶段model_index权威索引，SHA `fd5748b326f43fdc4490fd129eee6991e9501659fab25ff9124161087a43dbe3`。本地base、GroundingDINO、RTMW和图片/历史观察全部复用，不创建symlink。

任务venv为 `/root/.cache/spatialframe/visual-agent-rl-v1-env`，使用spatialframe解释器的system-site-packages，只读继承已验收版本；共享Conda不升级。CIFS上的首次venv创建因lib64 symlink失败，残留目录保留并忽略。首次tmux入口未继承PYTHONPATH，日志保留；实际命令必须在tmux内部显式设置：

```bash
cd /root/nas/spatialframe_tasks/visual-agent-rl-v1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY=/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python
$PY -c 'import mirrorframe.pipeline_v1 as p; print(p.__file__)'
$PY -m pip check
```

单题默认真实在线，checkpoint可传任何兼容本地语言LoRA；不需要数据集ID、缓存key或答案。首次运行产生UTC+host的新run，已有目录不覆盖：

```bash
$PY -m mirrorframe.pipeline_v1 online --image /path/to/image.jpg --question '当前问题' --checkpoint /path/to/adapter
$PY -m mirrorframe.pipeline_v1 replay --image /path/to/image.jpg --question '当前问题' --checkpoint /path/to/adapter
```

`--mode DYNAMIC`默认自主；`--mode FIXED`为外部固定调用；`--mode C0_FORCED_ANSWER`为外部固定answer前缀。replay只命中显式登记的精确问题，未知问题返回unavailable。GPU在每个worker加载前按UUID检查，自动选择一张实际空闲卡；无卡立即退出，不留等待器。

```bash
$PY -m mirrorframe.pipeline_v1 evaluate --checkpoint /path/to/adapter --output artifacts/runs/NEW_EVAL
$PY -m mirrorframe.pipeline_v1 live --checkpoint /path/to/adapter --output artifacts/runs/NEW_LIVE
$PY -m mirrorframe.pipeline_v1 rl --smoke --output artifacts/runs/NEW_RL_SMOKE
$PY -m mirrorframe.pipeline_v1 sft --smoke --output artifacts/runs/NEW_SFT_SMOKE
```

正式任务由tmux中的依赖controller顺序执行：smoke → 接受核查 → 一次正式RL → 冻结实际时间预算 → 一次追加SFT → V640/Agent强制直答 → RL/SFT三模式评价 → 三checkpoint的32题FIXED/DYNAMIC真实检查。当前Agent旧FIXED/DYNAMIC只有身份审计一致才导入。controller成功结束只是计算完成，仍需报告、独立复算和验收。

```bash
tmux new-session -d -s spatialframe-rl-smoke -c "$PWD" \
 'PYTHONPATH=/root/nas/spatialframe_tasks/visual-agent-rl-v1/src /root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python scripts/run_pipeline_v1.py --phase smoke'
# 仅在本轮smoke_acceptance.json实际passed且源码冻结后：
$PY scripts/run_pipeline_v1.py --phase formal --smoke-run /path/to/completed_smoke
```

正式controller也应置于tmux中运行。若 `launch_formal.json` 已存在，先核对其所属主机、run/status与实际进程，续接不得再次运行启动命令。每个run的identity/status保存主机、PID、命令、GPU、子进程与终态；日志在run内。客户端断开不会停止tmux。失败立即停止后续依赖，不无限重试。训练当前没有optimizer/scheduler/RNG恢复实现，不能声称无损恢复；异常保留部分产物，禁止拼接推理raw或静默重训正式实验。

每次推理raw含实际动作、强制前缀、生成后缀、token ID、工具请求/结果引用、V3 SHA、原图SHA、答案解析和分组件成本。实际tool目录保存原始请求/返回与V3 PNG。模型/后端身份在config/protocol，完整source_snapshot留NAS。参考概率、优势、KL、clip比例、梯度和更新日志在训练run。紧凑raw/指标/协议随Git，权重/图像/完整run/环境留NAS并在最终索引记录SHA。

报告入口为 `$PY -m mirrorframe.pipeline_v1 report --output /path/to/formal_run`；smoke验收为 `$PY -m mirrorframe.pipeline_v1 accept --smoke --output /path/to/smoke_run`。smoke通过才写冻结记录；正式launch存在后该命令拒绝重写历史freeze。正式验收用 `$PY -m mirrorframe.pipeline_v1 accept --output /path/to/formal_run`：计算仍在运行或证据缺失返回 `not_complete` 和missing；已完成计算后核对320组/5120轨迹、共同起点与保存、原监督顺序、预算、报告绑定及全部紧凑SHA。最终还需独立指标复算、浏览器和进程核验，不能把smoke验收当整轮完成。最终运行完整 `python -m unittest discover -s tests -v`，再独立从raw复算指标与配对。逐题页复用现有组件，只绑定127.0.0.1空闲端口，不声称验证用户的SSH转发。

最终证据放在 `artifacts/visual_agent_rl_v1/`：`independent_audit.json` 绑定raw来源清单、labels/protocol、metrics/costs SHA，覆盖4410＋490、50分层单元与40个配对比较；`browser_verification.json` 绑定review SHA、490卡片、全部唯一图片解码、筛选/原文和无页面异常；`method_audit.json` 绑定方法/手册SHA。`tests_final.json` 保存完整discover命令、日志SHA及src/scripts/tests的Python源文件SHA；`process_verification.json` 记录所属主机核实、compute_running=false、gpu_waiters=false和实际检查身份。以上是实际检查的记录，不由文件存在或阶段启动推断通过；无收益不影响工程验收，未运行不得通过。完整controller终态保留原记录，最终接受状态由acceptance.json表示。

## 2026-10-30 奖励诊断版本

旧正式方法、参数和结果保持冻结。新入口为 `python -m mirrorframe.reward_pilot`，协议在 `artifacts/reward_pilot_v1/protocol.json`；64训练题、53对校准，R-cost/R-acc从已验收Agent独立初始化，各16更新/256轨迹，只改变调用扣分0.02或0；2步warmup，末步LR0。smoke复用真实缓存、2次更新，不是新增在线后端证据。最多一张GPU，训练累计8h含smoke，评价1h，失败/超时保留部分产物。controller必须用tmux运行；launch存在时先核对所属主机，不重复启动。完成后运行 `scripts/finalize_reward_pilot.py --run RUN`，无新dev推理，无自动下一轮。

精确prefix逐token路径产生重复前向输入/视觉token，不能与唯一问题输入数混为一谈；旧57.7h墙钟匹配SFT约40.44遍不等于等FLOPs，也不能仅由暴露量断言过拟合。原RL最终贪心零调用与训练采样仍有调用是不同统计对象。
