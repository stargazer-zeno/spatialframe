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
