# Can anatomical resampling identify depth errors?

*Working appendix to the [pose decoder](sections.md). This analysis uses previously exposed MirrorQA training questions. The [protocol](../../reports/mq170_warning/protocol.md), [inspection counts](../../reports/mq170_warning/results.json) and [budget](../../reports/mq170_warning/coverage.json) document the selection and test.*

The decoder used depth on 64 of 609 development questions. All three backbones received the same tool decision on these questions, so we count each decision once. Both the original and the reflected depth map supported that decision. We asked whether moving the sampling locations within the same limb could reveal mistakes missed by this check.

We replaced the original foot or leg midpoint with the ankle or knee, respectively. After mapping each pair to the person's anatomical sides, five decisions reversed and five lost support across views. We fixed these ten cases before recovering the original correctness indicators. A competing rule selected the ten smallest depth margins. It normalized each absolute left–right difference by the 95th minus the 5th percentile of its own depth map and retained the smaller of the two normalized differences. A second control translated both windows together and ranked the resulting contrasts by their agreement with the original screen order.

| Inspection rule | Original errors among ten flags | Correct decisions flagged | Errors among 54 unflagged |
|---|---:|---:|---:|
| Joint disagreement | 1 | 9 | 12 |
| Normalized depth margin | 3 | 7 | 10 |
| Translated windows | 1 | 9 | 12 |

The original decoder made 13 errors. All five reversals occurred on correct decisions. The margin rule also flagged the sole error identified by resampling. Fixing each control to seven feet and three legs preserved its error count. A uniform draw of ten would capture 2.03 errors on average. The paired difference in errors detected per 64 decisions between resampling and the margin rule was −3.13 percentage points (95% source bootstrap interval −7.81 to 0.00, Holm-adjusted conditional exchange p = 0.889). With 51 linked groups the interval was −8.20 to 0.00. The small number of discordant errors limits the comparison.

We retained the original decoder. Resampling did not meet our prespecified condition for evaluating an additional direct-answer call. No answers changed. These observations cannot identify whether the residual failures arose from localization, depth estimation or the use of camera depth as a proxy for an action.
