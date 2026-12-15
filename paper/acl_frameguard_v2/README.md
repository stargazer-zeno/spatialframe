# FrameGuard v2 匿名论文定稿

用途：阅读终稿、查阅中文对照和核验论文图表。英文排版稿见 [main.pdf](main.pdf)，逐节中文说明见 [manuscript_zh.md](manuscript_zh.md)，页码、来源哈希及图表校验值见 [paper_audit.json](paper_audit.json)。

归档内含完整 TeX 工程、ACL 样式、文献库、已生成的标量、表格与矢量图。在归档的临时副本中依次运行 `pdflatex main`、`bibtex main`、两次 `pdflatex main`，再运行一次 `pdflatex main` 稳定审阅行号。

从指标重建时，请在任务仓分支 `research/ag-agent-v2-20261213` 根目录运行：

```sh
conda run -n spatialframe python paper/acl_frameguard_v2/scripts/build_acl_tables_and_figs.py
conda run -n spatialframe python paper/acl_frameguard_v2/scripts/verify_acl_paper.py
```

脚本读取任务仓的 R0–R6 报告、终版包回执、Interactive-GRPO 指标，以及相邻 NAS 工作树 `native-joint-evidence-v1/artifacts/runs/native_fallback_official_20261129T151141Z_pengxingchen-91/metrics.json`。表 3 的历史行以各方法自己的 Init 为基准，翻转次数按三个种子合计。完整指标复核需要上述源数据；阅读与 TeX 排版可直接使用本归档。
