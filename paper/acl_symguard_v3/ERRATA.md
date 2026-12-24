# SymGuard v3 勘误 / Errata

请将本页与 [S6b 英文稿](main.pdf)和[中文稿](manuscript_zh.md)一起阅读。以下文字订正第 3 节的输入披露及表 2 前两行的含义，保留全部原始分母和得分。

Read this note with the S6b review copy. It clarifies the inputs in Section 3 and the first two rows of Table 2. All denominators and scores stand as printed.

## 1　参考系解析的输入 / Inputs to frame parsing

**中文订正。** v3 的规则解析器读取公开题干、选项以及 `benchmark` 和 `subset` 两个元数据字段。图像及其可见标记供视觉环节使用。子集名可直接提供任务线索，例如 `screen` 可触发相机坐标系，`body` 可触发身体系。解析得到的参考系和关系又进入路由特征。解析器不读取金标或配对题的答案。现有结果衡量的是有这些元数据时的系统表现，无法由此推断去掉来源标识后仅凭图文识别参考系的能力，也无法量化元数据贡献了多少增益。

**English correction.** The v3 rule-based parser reads the public question, answer options, and the `benchmark` and `subset` fields. The visual stages use the images and visible markings. Subset names can supply task cues. For example, `screen` can select a camera frame and `body` can select a body frame. The resulting frame and relation enter the routing features. The parser does not read gold answers or paired outcomes. The reported evaluation measures performance with these cues available. It neither establishes frame recognition from images and language alone nor isolates the effect of the metadata.

[英文原句](sections/03_grammar_perception.tex#L6) · [中文原句](manuscript_zh.md.in#L37) · [公开记录与密封字段 / Public and sealed records](../../scripts/v3_s0_setup.py#L65-L69) · [解析规则 / Parser](../../src/mirrorframe/spatial_grammar_v3.py#L27-L82) · [评测输入 / Evaluation inputs](../../scripts/v3_s2_build_corpus.py#L309-L320) · [路由特征 / Routing features](../../src/mirrorframe/symguard_rl_v3.py#L177-L194)

## 2　表 2 的 MirrorQA 分组 / MirrorQA rows in Table 2

S4 按选项数分组。引用时请使用下表中的订正行名。S4 grouped the test questions by number of choices. Use the corrected row names below when citing the results.

| 原行名 / Printed | 订正行名 / Corrected | 题数 / Questions | 人物 / Human | 动物 / Animal |
|---|---|---:|---:|---:|
| Human | 二选一 / Two choices | 829 | 725 | 104 |
| Animal | 四选一 / Four choices | 278 | 0 | 278 |
| MirrorQA test | MirrorQA test | 1,107 | 725 | 382 |

两行都含动物题。行间差异混合了选项数与主体构成，不能据此比较人物和动物的难度，也不能从二选一汇总分恢复两类主体各自的成绩。后续 P5 行、Pair 的双题全对口径及 `evidence_verified=false` 保持不变。

Both rows include animal questions. Choice count and subject composition vary together. The contrast cannot establish relative difficulty for humans versus animals, and the pooled two-choice scores do not recover either subject-specific score. The P5 rows, the requirement that both answers in a pair be correct, and `evidence_verified=false` remain unchanged.

[题量来源 / Composition](../../docs/mirrorqa_native_pipeline_research.md#L39-L45) · [分组代码 / Grouping](../../scripts/v3_s4_evaluate.py#L236-L243) · [独立复算规则 / Recount rule](../../scripts/v3_s4_recount.py#L55-L57) · [S4 7B](../../reports/v3_s4_benchmark_eval/README.md#L64-L65) · [S4 4B](../../reports/v3_s4_benchmark_eval/README.md#L288-L289) · [表格映射 / Table mapping](scripts/build_symguard_paper.py#L69-L72) · [英文表 / English rows](tables/tab2_body_p5.tex#L3-L5) · [中文表 / Chinese rows](manuscript_zh.md#L90-L99)

## 3　结论边界 / Scope of the evidence

在 9,349 题混合标签并集上，Balanced 相对 RGB 的增益为 7B +8.54、4B +6.49 个百分点。与预算对齐的 CE 比较，7B 的差值为 +0.06 [−0.11, +0.25]，4B 为 +1.53 [+1.16, +1.92]。前者区间跨零，后者支持该配置下的改善。不能将相对 RGB 的全部收益归因于强化学习，也不能外推为两套基座或新来源上的普遍优势。

On the mixed-label union of 9,349 questions, Balanced gained 8.54 points on 7B and 6.49 points on 4B over RGB. Against budget-aligned CE, the paired differences in percentage points were +0.06 [−0.11, +0.25] on 7B and +1.53 [+1.16, +1.92] on 4B. The 95% interval includes zero on 7B and supports a gain in the tested 4B setting. These comparisons cannot attribute the full RGB gain to reinforcement learning or establish an advantage across backbones or new sources.

[并集与区间 / Union and intervals](../../reports/v3_s4_benchmark_eval/README.md#L5-L9) · [配对差值 / Paired contrasts](tables/budget.tex)

## 4　版本与重建 / Provenance and rebuild

| 项目 / Item | 标识 / Identifier |
|---|---|
| S5 证据提交 / Evidence commit | `13b7a3058e9db85fe3ab9307a1b17cd54bcd65d4` |
| S6b 审阅稿提交 / Review copy commit | `bf4433d300b29e61be598ff97e6e9c6b637fcd2f` |
| S6b PDF SHA-256 | `f5d0567776f902d73dabc552572f52eb6dcde504cc956514dc498f0e699270ba` |

本页仅依据代码与既有汇总订正。未查询逐题金标、重跑推理或重新评分。原 PDF、稿源、表格和[审计记录](paper_audit.json)保持原样。完整构建还会读取封存答案、策略及预测矩阵，当前快照缺少[部分原件](../../reports/v4_local_restore/README.md#L62)。

This note uses code and existing summaries. No item-level gold was accessed and no inference or scoring was repeated. The frozen manuscript, PDF, exhibits and audit remain unchanged. The [builder](scripts/build_symguard_paper.py#L145-L160) requires sealed answers and policy outputs. Some original assets are absent from this snapshot.

1. 获准访问且备齐封存资产与排版工具后，在独立版本中核对 S0–S5 回执。With authorized access, restore the original assets and toolchain and validate the stage receipts in a separate revision.
2. 同步修订[英文第 3 节和表注](sections/03_grammar_perception.tex)、[中文模板](manuscript_zh.md.in)与表格生成器的显示名，保留 S4 原键和数值。Update the English prose and caption, Chinese template and table display names together. Preserve the S4 lookup keys and scores.
3. 按[构建说明](README.md)重新生成表格、中英文稿及审计，核对数值与版面并重新审阅变更后的 PDF。Follow the build instructions, verify the regenerated exhibits and both manuscripts, and review the new PDF. The [prior visual approval](scripts/verify_symguard_paper.py#L214-L225) applies only to the matching PDF hash.
