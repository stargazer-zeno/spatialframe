# R2 本地工具栈部分交接

用途：定位 R2 代码、权重及真实探针回执，供下次单卡采集接续。机器输出均为辅助特征，evidence_verified=false。

AP-10K HRNet-W32 官方文件为 114,918,975 字节。完整指纹及两次队列作业见 [status.json](status.json)。权重位于共享模型目录 ap10k_animal_pose，RTMW 的同哈希 ONNX 位于共享模型目录 rtmw_pose。CPU 上严格加载官方 state_dict，通过真实训练图片 DINO 主体检测、翻转配对热图解码和局部候选生成。该探针仅覆盖几何，未运行 9B，未计入任何正式分母。

93 节点首次探针在下载清单写入前退出。修正 Python 3.10 下载校验兼容性后安装成功。再次申请卡时可用节点均忙，排队超过 60 秒后撤销。正式观察为 0/3910，无阈值、盲封存、实测准确率、端到端延迟或格式错误率。查阅历史 P1 评分表结构时显示了首个 dev ID 的历史答案。官方 dev/test 金标文件未由 R2 评分程序打开；披露此条历史暴露，后续报告应保留。校准仅允许训练金标。

## 审计修复与执行

公开问句的询问名词决定局部类别。足端仅取 AP-10K 的 7、10、13、16 号点，整肢取三关节包络。眼取 0、1 号点，耳和角由 DINO 提议。DINO 框优先匹配同主体姿态包络；缺少可靠匹配时，人体使用 RTMW 距离边际，动物使用同主体关键点簇。训练期按 4B、9B 分别拟合，共用三种子的全分母 Circular 命中数目标。每个留出折的阈值由其余四折产生。无解剖投票时保留原图循环答案。

单卡入口为 `python scripts/v2_r2_gpu_pipeline.py RUN`。模型复用于两题探针与三个划分的正式观察；每个读出规模只初始化一次基座。身份一致的 RUN 可以从训练或评价观察的已完成前缀接续。封存、计分与复算分别用 `python scripts/v2_r2_evaluate.py seal RUN`、`python scripts/v2_r2_evaluate.py grade RUN` 和 `python scripts/v2_r2_recount.py RUN`。历史 Pure-Local 仅有 dev 配对明细。

预注册见 [protocol.json](protocol.json)，正式 GPU 提交前全套 582 项单测通过，见 [unittest.log](unittest.log)。

首轮两题探针峰值 20,974,331,904 字节。全量公开题面复核发现 4 道训练题和 6 道测试题包含 `rhinoceros' hind hooves`、`which of its eyes` 等首版未覆盖的短语。首轮作业保留为过程记录。修订后用公开题面逐条检查，train/dev/test 的未解析部位均为 0。修正版在每个评测划分按公开 ID 散列固定抽取 20 题，另测需要原图回退时的物理循环前向耗时。 修正版全套 583 项通过，覆盖模型复用、切换顺序与全部 18 个前向入口。

训练监督来自 `native_final_review_v2/train_gold.jsonl`。已核验 2247 个训练 ID、逐题选项数及清单 SHA-256。旧入口引用的 `native_official_v3/train_gold.jsonl` 仅 2152 行，其中 620 个冻结训练 ID 缺失。CPU 对三种子封存原图 logits 实际重放的训练 Circular 正确数为 4B 1669/1646/1685，9B 1699/1699/1701，各自分母 2247。新全套 584 项测试通过。
