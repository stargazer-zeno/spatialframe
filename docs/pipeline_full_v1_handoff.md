# 全量标注运行与续接

用途：查看tmux任务、断SSH后的运行状态及异常续接。输入artifacts/pipeline_full_v1/full_launch.json，输出run状态；不启动训练。当前事实以progress顶部及run/controller_status.json为准。

在当前独立checkout运行，使用已验证环境：

```bash
cd /root/nas/spatialframe_tasks/visual-agent-rl-v1
export PYTHONPATH="$PWD/src"
/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python -c 'import json; print(json.load(open("artifacts/pipeline_full_v1/full_launch.json"))["run"])'
tmux ls
```

将上述run路径代入：

```bash
/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python scripts/annotation/pipeline_full.py status --run RUN_PATH
```

`labels`→`animal-tools`→`human-candidates`→`human-tools`→`report`自动串接。最后状态awaiting_actual_assistant_review表示API计算结束但未验收，不能用于正式训练。server tmux不依赖SSH客户端在线，服务器/API自身中断仍可能停止。

若controller退出：先核对host、tmux和实际PID，确认没有活动写入者；读失败raw与status，处理网络/鉴权问题后，用同一源码、输入、模型和run恢复：

```bash
/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python scripts/annotation/pipeline_full.py controller --run RUN_PATH
```

恢复也应放入新的独立tmux会话并保存stdout；不要重复执行prepare/new-run，不改旧raw，不在运行中改绑定源码。源码/API模型身份变化需新版本迁移，不能绕过身份校验。若GPU阶段resource_blocked，API成果保留，确认空卡后同controller恢复即可；不留等待器。

全部自动阶段完成后按required_reviews.json和冻结spotcheck_plan实际查看；错误组扩查；记录assistant_checks.jsonl真实签名，再publish。新数据分人物、动物原题、动物新生成题；旧1300图及V8目录保持原样。近重复候选和历史评价训练禁用。负结果/未解决/原图回退不删除。

当前正式run：`/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261115T062944Z_pengxingchen-91_pipeline_full_v1`；tmux：`pipeline-full-v1-20261115`。源提交`253845f2e46dc14acc0d9f1c0f88d4e64512747f`，不要将后续文档提交当推理起点。

最终复核额外复看smoke分歧案例mq_b5bc200d55338c5aee44和mq_c78e75902c0cc4ab6caa，防止不同请求重新误收；额外检查同样保留真实来源，若发现错误仍扩查对应组。
