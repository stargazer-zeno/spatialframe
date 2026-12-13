# R2 本地工具栈部分交接

用途：定位 R2 代码、权重及真实探针回执，供下次单卡采集接续。机器输出均为辅助特征，evidence_verified=false。

AP-10K HRNet-W32 官方文件为 114,918,975 字节。完整指纹及两次队列作业见 [status.json](status.json)。权重位于共享模型目录 ap10k_animal_pose，RTMW 的同哈希 ONNX 位于共享模型目录 rtmw_pose。CPU 上严格加载官方 state_dict，通过真实训练图片 DINO 主体检测、翻转配对热图解码和局部候选生成。该探针仅覆盖几何，未运行 9B，未计入任何正式分母。

93 节点首次探针在下载清单写入前退出。修正 Python 3.10 下载校验兼容性后安装成功。再次申请卡时可用节点均忙，排队超过 60 秒后撤销。正式观察为 0/3910，无阈值、盲封存、实测准确率、端到端延迟或格式错误率。查阅历史 P1 评分表结构时显示了首个 dev ID 的历史答案。官方 dev/test 金标文件未由 R2 评分程序打开；披露此条历史暴露，后续报告应保留。校准仅允许训练金标。

## 继续执行

在项目根目录使用 spatialframe 环境及 TMPDIR=/tmp、PYTHONPATH=src:scripts、HF_HUB_OFFLINE=1、TRANSFORMERS_OFFLINE=1。新建 UTC 与主机标记的 RUN，队列以本项目为 --project，申请单卡。计时默认全部重新检测。先以 collect 的 --limit 1 在独立目录检查 9B 显存和实际耗时，再开始正式运行。

1. 对 train、dev、test 分别运行 `python scripts/v2_r2_collect.py RUN SPLIT`。保存每道题的候选、首 token 分差和分项计时。
2. 运行 `python scripts/v2_r2_calibrate.py RUN`。五折留出阈值用于训练库，全部训练样本重估阈值用于部署；目标为有解剖投票的训练题正确数减错误数。
3. 对两个规模、三个种子与三个划分运行 `python scripts/v2_r2_forward.py RUN SIZE SEED SPLIT`。逐循环同题 batch；不可用时读已有原图 logits。回退时的 readout_seconds 仅为重放耗时，正式系统延迟结论仍须补固定样本无缓存回退前向。
4. 先运行 `python scripts/v2_r2_evaluate.py seal RUN`，再运行 `python scripts/v2_r2_evaluate.py grade RUN` 和 `python scripts/v2_r2_recount.py RUN`。评分只比较有真实配对记录的方法，旧 Pure-Local 仅 dev 有记录。实际结果、独立核验回执和性能目标待验收。
