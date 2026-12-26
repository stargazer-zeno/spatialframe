# MQ39 · Does the extra hand belong to the same person?

Use this [frozen design](protocol.md) and the commands below to reproduce the [offline counts](summary.json) and [post hoc overlap audit](audit.json). No new model inference or QA evaluation was performed.

**Decision.** Keep the original-image fallback. A close pose match can support a diagnostic comparison, but cannot establish that the crop contains the person named by the question. Test re-localization on all 240 training images, including the existing pairs. Count losses alongside recoveries.

## MirrorQA feasibility

We matched both MQ37 archives to the same 240 MQ8 training images, checked their pixels and reconstructed the hand choices. We compared each archived pose with itself, so this only measures whether the matching rule has enough information under perfect repetition.

| Original candidates | Images | Clear self-match | Too few anchors | Uncertain side |
|---|---:|---:|---:|---:|
| Left only | 13 | 10 | 2 | 1 |
| Right only | 28 | 23 | 4 | 1 |
| Neither | 5 | 1 | 4 | 0 |
| Too close or tied | 10 | 6 | 0 | 4 |
| Usable pair | 184 | 174 | 9 | 1 |
| Total | 240 | 214 | 19 | 7 |

Of 41 single-hand cases, 33 pass this self-check. Six lack the minimum anchors on the original side of the comparison, so even perfect new detections cannot meet this rule in those six. Two have weak side separation under repetition. The 33 are **not** observed recoveries. Even among 184 existing pairs, 10 fail the self-check. Replacing all original predictions would expose those cases to unnecessary changes.

## Can distinct records pass the same check?

Halpe training data contain 41,712 annotation records for 36,120 photo names. Among 6,617 unordered same-photo pairs from 4,711 photos, 477 pairs on 475 photos passed. With box IoU ≥0.30, 463/1,353 passed (34.2%). Below that overlap, 14/5,264 passed (0.27%). The denominators include insufficient evidence. Photos may occur in both strata.

**Post hoc check.** The unusually high overlap result prompted a duplicate audit. Among 477 passing pairs, 325 had zero median anchor displacement, 84 matched exactly on the first 13 joint coordinates and binary visibility flags, and none shared identical boxes. These conditions can overlap. Even below 0.30 IoU, 10 of 14 matches had zero median displacement. Distinct annotation IDs may reuse points or refer to the same individual. The result cannot estimate a wrong-person rate. No threshold was changed.

## Reproduce

From the repository root with the original sealed MQ16, MQ8 and MQ37 run directories, local training images and the pinned public Halpe training annotation file, run

```bash
python -B scripts/mq39_check.py "$MQ16" "$MQ8" "$MQ37_RUN" "$HALPE_JSON" "$NEW"
python -B scripts/mq39_audit.py "$HALPE_JSON" "$NEW" "$NEW/audit.json"
python -B -m unittest discover -s tests -p 'test_mq39*.py' -v
```

On an allocated compute node only, use the MQ33 pose environment and weights with one assigned visible GPU. Start with the 20-image diagnostic cohort, review completeness, full-frame repeatability and cost, then use a fresh directory for full capture. The balanced smoke cohort cannot estimate prevalence.

```bash
python -B scripts/mq39_capture.py smoke "$MQ16" "$MQ8" "$MQ37_RUN" "$SMOKE" --models "$MODELS"
python -B scripts/mq39_capture.py replay "$MQ16" "$MQ8" "$MQ37_RUN" "$SMOKE"
```

Raw poses, per-image records and tool metadata remain local. Anonymous sorted points are conditional proposals only. Unresolved selections are empty. Uniqueness is assessed among compatible detections only and may miss people with incomplete poses. The detector receives only the person category. Matching the actor to the question requires a separate test. No independent person labels or new training examples are claimed.
