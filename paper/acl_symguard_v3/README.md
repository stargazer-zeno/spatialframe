# SymGuard ACL review copy

> **[请先读双语勘误 / Read the bilingual errata](ERRATA.md)** — v3 解析器使用基准及子集元数据。表 2 前两行按选项数分组。The parser uses benchmark and subset metadata. Table 2 groups MirrorQA questions by choice count. The frozen PDF and scores are unchanged.

Purpose and use. Build the anonymous English paper and its Chinese counterpart from the frozen S0–S5 evidence. The project root is the working directory for these commands. The full build needs the shared NAS geometry, canvas, image and policy archives, the spatialframe Conda environment, pdfLaTeX, BibTeX and Poppler. It runs on CPU and does not run model inference. The architecture figure replays a small frozen routing head on recorded RGB probabilities.

```sh
conda run -n spatialframe python paper/acl_symguard_v3/scripts/build_symguard_paper.py
conda run -n spatialframe python paper/acl_symguard_v3/scripts/render_figures.py
TMPDIR=/tmp conda run -n spatialframe python paper/acl_symguard_v3/scripts/verify_symguard_paper.py
TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v >paper/acl_symguard_v3/unittest.log 2>&1
```

The verifier pins the compact report JSON to the S5 handoff commit, validates the stage receipts and their bound inputs, rebuilds the exhibited files in a temporary directory and compares their bytes. It checks the accuracy cells in the main benchmark and fault tables independently against per-seed scores. It compiles with pdfLaTeX, BibTeX and two more pdfLaTeX passes, followed by a line-number stabilization pass. It checks the PDF text, exhibit bounds, bibliography, anonymity and main-text boundary, then publishes the PDF and audit. Update the Chinese source template when editing prose. Template placeholders use the same scalar bindings as English and insert the actual typeset table rows.

## Reading the exhibits

Figures 1–3 use the selected first 4B seed. Recorded canvas checksums apply to the actual clean or injected condition. An available layout can be displayed even when no posterior VLM was called. Figure 2 labels the executed policy distribution before the argmax, the depth in metres and the fused torso direction over the azimuth density. Its lower row uses several questions. Figure 4a uses 7B, whereas 4b and 4c use 4B. The timing error bars are percentile intervals over resampled source groups in the S5 trials. Table 6 uses the paired intervals in the S5 recount.

Tables 1–5 use 7B / 4B order. The P5 union and protocol-specific scores have different labels for some aliases. The staged 4B accuracy gain over Det rounds to 15.17 pp when calculated before display rounding; subtracting displayed endpoint percentages yields 15.16 pp. The published S5 static lower bound in MiB is divided by 1024 to obtain GiB. The appendix counts errors after a half-turn by executed branch and separates invalid-geometry exits from confident agreement.

## References and delivery

Each bibliography key is associated with primary metadata in bib_audit.json. arXiv dates describe the preprint, while meeting years in the new BibTeX entries describe the cited proceedings. For MirrorQA, the publisher's BibTeX resolves the order of Jie Zhai's name. The review package reuses the official style and bibliography style bytes from the earlier project. Git stores the finished paper, editable sources, compact exhibits, audit and test log. Rebuilding from another storage system requires transfer of the frozen runs described in the stage reports. The S6b review is recorded in paper_audit.json. The verifier renders all pages at 150 DPI in /tmp/acl_symguard_v3_preview and retains the review only when the rebuilt PDF matches the reviewed SHA-256. Run these commands from the SymGuard research checkout with the package under paper/acl_symguard_v3.
