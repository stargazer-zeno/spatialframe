# Project working rules

Purpose: persistent Codex execution and handoff rules. Usage: read at session start with the current progress summary; consult task-specific guides as needed.

## Continue with minimal friction

- Start with `docs/progress.md`, Git status and current commit. Read only the relevant parts of `docs/implementation_plan.md`, `docs/next_stage_server_guide.md` and `docs/experiment_protocol.md` for the task. Historical archives are reference material, not mandatory session reading.
- Continue the latest authorized stage autonomously, delivering a final review package. Ask only for necessary missing inputs or material scope decisions, not repeated permission for already authorized work. Future-stage requirements must not block independent current-stage development.
- Default development annotation: local automatic preannotation, assistant supervision, then user review. Accepted pilot: `data/annotations/assisted_reviewed_v1/manifest.json`. Do not restart completed annotation because a new machine lacks ignored submissions or old runs.
- New servers use Conda (`spatialframe`) and `scripts/download_model.py`. Use activated `python` or `conda run -n spatialframe python`; the existing local `.venv` remains usable. Model precedence: explicit CLI path, `SPATIALFRAME_MODEL_DIR`, project cache. Never assume an old absolute path or GPU index.
- Check dependencies after installation/changes, data at first use or after changes, GPU immediately before use. Reuse valid checks for unchanged inputs; do not repeatedly load/hash large models just to confirm an unchanged setup.
- Run relevant tests during code changes and one complete `python -m unittest discover -s tests -v` at stage delivery after code/data/scoring/annotation/tool/training changes. Pure documentation changes need links/commands/diff checks only. Repeat checks only after relevant changes, failures or unresolved concerns. Do not write tests that only mirror low-impact formatting edits.

## Research integrity and resources

- Preserve `data/mirrorqa_dedup_v1`, original `idea`, review records and run directories. Put derived data in versioned directories. Archive historical documents; remove only proven regenerable caches, not unknown files.
- Machine predictions and legacy answers are never independent human evidence. Preserve assisted provenance and `evidence_verified=false`; report actual outcomes and failures. Rendering creates no new evidence; unavailable tools return unavailable.
- Keep model inputs separate from gold, filenames, option order and paired answers. Direct-answer baselines may explicitly receive options under a separately marked protocol. Existing splits have historical exposure; independent final claims need new-source data and a frozen protocol. See experiment protocol for research details.
- Initially use at most one free GPU and never stop other users' processes. Missing GPU/model resources do not block CPU implementation or reporting. Do not mark unrun experiments or gated later stages complete.

## Files and documentation

- Maintain `docs/file_index.md` in the same commit whenever adding/moving/removing a file or changing its purpose. Individually index source, scripts, configs, docs and tests; batch datasets/images/generated outputs by directory with their generator/manifest. Include purpose, usage, inputs/outputs and active/archive/generated status.
- New or substantively changed handwritten files need a short header explaining purpose, usage and main inputs/outputs: Python module docstring; shell comment after shebang; supported config comments; Markdown purpose/usage after title. Libraries document their callers rather than claiming a CLI.
- Do not inject comments into strict JSON/JSONL/CSV, binary files or generated artifacts. Use the index/manifest/sidecar documentation. Backfill untouched legacy headers when those files are next edited; do not rewrite original data or all historical files for annotation compliance.
- Keep one source of truth: progress for current state, implementation plan for task order, experiment protocol for research requirements, migration guide for setup, file index for navigation. Link instead of repeating full rules. No new approval hooks or documentation enforcement framework is required.

## Cross-server handoff and Git

- Default to one active server per task. Before handoff, record branch/source commit, completed commands, artifacts, interrupted runs, missing resources and the next action. Parallel work uses separate branches and run IDs.
- Inspect and preserve local changes before fetching/updating. Fast-forward where possible; resolve divergence without reset/force-push or silently stashing user changes.
- New experiment IDs include UTC time and host tag. Resume only if the runner supports it and code/input/model/config match. Current inference has no resume support: keep partial runs and use a new ID. The download script separately supports pinned download retries.
- Commit compact reports, metrics and artifact indexes. Weights, full runs, private submissions and environments remain outside Git; record transfer location/checksum/status as needed. Never claim ignored files were backed up by pushing Git.
- At completed milestones and handoffs, update progress and file index, run applicable checks, commit task changes, push the current task branch to origin and verify remote synchronization (authorized ongoing workflow). Preserve local commits if push fails and report the failure. Review separate branches before merging.
