# Project working rules

- Read `docs/progress.md`, `docs/implementation_plan.md`, and `docs/experiment_protocol.md` before continuing research work.
- Preserve `data/mirrorqa_dedup_v1` and the original `idea` files. Put derived data in versioned directories.
- Never turn model predictions or legacy answer labels into independent human evidence annotations.
- Current MirrorQA splits have historical exposure. No claims of independent final performance without new-source data and a frozen evaluation protocol.
- Keep inference inputs separate from gold, option order, filenames and paired answers. Direct-answer baselines may explicitly receive options; mark that protocol separately.
- Real tool calls only. Unavailable pose tools must return an explicit unavailable result. Rendering creates no new evidence.
- Run ` .venv/bin/python -m unittest discover -s tests -v` after changes affecting data, scoring, annotations, tools, or training labels.
- Preserve run directories. New experiments get new IDs; record source snapshots and model/config provenance. Re-scoring old runs uses a new metrics filename.
- Check GPU availability before use. Initially use at most one GPU and do not stop other users' processes.
- Record completed steps, commands, evidence, failures, pending human inputs, and next actions in the progress log. Do not mark gated future stages complete.
- Continue already authorized independent work without repeated permission requests. Human annotation requirements are data dependencies, not permission gates.


- Default development annotation workflow: local automatic preannotation, assistant supervision, then user review. Preserve `assisted_single_human_v1` provenance; never relabel it as independent evidence. Latest accepted pilot: `data/annotations/assisted_reviewed_v1/manifest.json`.

## Cross-server continuation

- Also read `docs/next_stage_server_guide.md` at session start. Inspect Git status, current commit, and local resources before choosing work. Follow the latest authorized stage in the progress log; do not restart completed stages because a machine lacks ignored artifacts.
- Treat project completion, locally available evidence, and execution readiness as separate facts. Use `scripts/check_readiness.py` (read-only by default); accepted reviewed pairs can support diagnostics without the original submission. Full submission revalidation requires restoring that submission.
- Use repository-relative data paths and explicit machine-local model paths. Discover a free GPU on each machine; never copy an old GPU index blindly. Missing GPU/model resources do not block independent CPU implementation, validation, and documentation work.
- Default to one active server per task. Before handoff, save work and record the branch/commit, current task, completed commands, artifacts and checksums, interrupted runs, missing resources, and exact next action. Concurrent work requires separate branches and run IDs.
- Before updating a checkout, inspect and preserve local changes. Fetch and fast-forward when possible; resolve divergence without discarding work or force-pushing. Do not silently stash, reset, or overwrite user changes.
- Give every experiment a unique ID including UTC time and a host tag. Resume only when the runner explicitly supports it and code/input/model/config identities match. The current inference runner has no resume support: preserve partial runs and start a new ID. Never merge mismatched partial outputs into a successful run.
- Keep reproducible reports, metrics, and artifact indexes in Git. Weights, full runs, private submissions and environments remain outside Git; document their transfer location, checksum, and transfer status. Git push is not a backup of ignored artifacts.
- Continue authorized work autonomously through the current stage and deliver a final review package. Ask only for necessary missing inputs or material scope decisions. Do not mark blocked GPU runs or gated future stages complete.
- At each completed milestone and server handoff, update the progress log, run applicable tests, commit task changes and push the current task branch to origin (authorized ongoing workflow). Verify remote synchronization and report any failure; never claim unsynced work is available on another server. Do not merge separate work branches without reviewing their changes.
