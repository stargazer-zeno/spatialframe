# Body-relative spatial reasoning · What does the question contribute?

Manuscript working text for the [measurement analysis](measurement.md). The [frozen protocol](../../reports/mq168_transfer/protocol.md) and [paired results](../../reports/mq168_transfer/README.md) define the comparisons. This section concerns only the existing MirrorQA archive.

## Separating measurement from direction

Consider a question about which leg is straighter. The system must identify an observable quantity, here the degree of bending, and determine which side to report, here the side with less bending. We separate these decisions while holding the person, body part, route, evidence availability, thresholds and fallback fixed. For an eligible question let each available measurement vote for an anatomical side. Given a measurement index and a comparison direction supplied by the question, the decoder either returns that vote or reverses it. For camera depth we first align the image ordering with the person's own sides.

We replayed six frozen decision rules on archived observations. A fixed rule uses the first available measurement in a predefined order. Both the fixed and question-specific rules were evaluated with the question's direction and with a positive direction throughout. Two more controls learn ordered lists from 214 training questions, with or without access to direction. The rules can exploit the original routing and the pattern of available measurements. This experiment estimates the conditional contribution of the final decision after routing.

|Measurement rule|Direction|Correct of 143|Full repairs|Full harms|
|---|---|---:|---:|---:|
|First available|Positive|98|25|4|
|First available|Question|116|4|1|
|Question-specific|Positive|99|23|3|
|Question-specific (Full)|Question|119|0|0|
|Fitted list|Learned per measurement|98|28|7|
|Fitted list|Learned sign times question direction|112|9|2|

Holding the question-specific measurement fixed, using direction corrected 23 answers and damaged three. Even the fixed order gained 18 correct answers when given direction. With direction available to both, the question-specific rule differed from the fixed order on only five questions, all in geometry. The main paired difference was +0.27 percentage points over 1,107 items (95% source-cluster bootstrap interval −0.09 to +0.72, exact two-sided sign-flip test with Holm correction across five contrasts, p = 0.375). After removing exact question strings shared with the training or development pools, the difference fell to one correct answer among 629 items, including 87 eligible questions.

All three backbones share these 143 decisions. The other 964 predictions per backbone remained unchanged. Cyclic option scoring gave identical paired changes. We count each shared decision once. The 45 eligible camera-depth questions cannot distinguish the two principal rules because both prioritize the same depth cue. Depth accounts for 17 of 24 misses on the measured branch. Answer labels alone do not locate the failing step.

## Scope

The evidence supports retaining the direction of a bilateral comparison. It gives limited support for a distinct benefit of selecting a measurement once direction is available. The positive-only control deliberately removes essential information. Improving on that control alone does not establish novelty. The benchmark has been examined previously. We report a diagnostic of the existing system, with no additional model inference and no increase in the original system's score. An independent evaluation would require native questions with matching subject-relative definitions, and a matched comparison to structure-aware methods such as [SLP](https://arxiv.org/html/2612.30357v1#A3.SS5).
