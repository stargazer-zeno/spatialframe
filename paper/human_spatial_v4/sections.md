# When a shared pose estimate changes every answer

*Working sections for a methods paper on human-centric spatial reasoning. This draft describes a frozen decoder and an exploratory analysis of previously used MirrorQA training images. The [evidence notes](README.md) distinguish prior comparisons from the new analysis.*

## Problem and method

**A visible side can differ from a body side.** Consider a person facing the camera with one foot raised. Recognizing the raised foot and mapping it to the person's own left or right are distinct operations. For two ordered candidates, let $a=+1$ when the requested state belongs to the image-right candidate and $h=+1$ when that candidate is anatomically right. The other value of each variable is $-1$. The answer is $y=ah$. Simultaneously reversing both estimates preserves $y$. A correct final answer alone therefore cannot establish whether the system located the action or recovered the person's reference frame.

**Measure what the question requires.** A leg marker in our decoder requires the midpoint of a knee and an ankle. A missing knee prevents that marker from being drawn. It can still be possible to compare the heights of both ankles. This distinction gives us two separate decisions. Can the requested relation be measured with the landmarks that are visible? If that measurement is inconclusive, can the model compare two marked candidates?

Our baseline **M** estimates a full-image pose. It applies a fixed question parser and tests whether the required landmark differences clear the corresponding margins. For example, a height comparison must differ by at least 0.035 image heights. When both candidates are available and a front/back predicate can be parsed, the decoder can compare local depth on the original image and its horizontally flipped counterpart. The two aligned estimates must yield the same nonzero sign. An inconclusive measurement with a usable pair leads to two marked-image queries with swapped colors. We align their score differences to the same screen order and map the selected candidate back to the body. For missing pairs, M can use a sole visible side or attempt to recover the pair from a selected person crop. Its last fallback in this training replay is direct prediction with both option orders.

**Local measurement before fallback.** Our extension **Full** changes M only for foot or leg questions when full-image geometry is inconclusive and two screen markers cannot be formed. A frozen controller requests detections and crop poses as needed. It reuses a measurement only for the same crop. A successful rule returns one shared anatomical-side decision. When no rule returns a decision, the original fallback remains in force.

| Route | Required observation | Decision |
|---|---|---|
| Local geometry (G) | The question resolves to a person and a supported relation | Apply the original relation test to the person's crop. |
| Direction (E) | The question resolves to a person and a signed front/back predicate | Compare vertical image coordinates in the crop, using paired candidates or the available bilateral height cues. Apply the predicate's polarity. |
| Single detection (S) | Person selection fails for a parsed direction question and exactly one person is detected | Apply the direction test to that crop. |

E and S use a 2D projection cue. A single detection does not establish that there is only one person in the image. Each rule can propagate a common error to every backbone. Neither a learned tool policy nor new training is involved.

## Development study

We replayed the archived model responses and measurements on 609 previously used training questions, comprising 240 hand, 245 foot and 124 leg questions. All model comparisons use the same denominator. Tied responses count as incorrect. Our primary comparison in this replay is Full against M. We retain the [original comparison families](../../reports/mq138_integrated/protocol.md). The shared-decision analysis below is post hoc.

| Backbone | M | Full | Fixed | Lost | Change in pp [95% interval] | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 473 | 483 | 12 | 2 | +1.64 [0.49, 3.02] | 0.0586 |
| Qwen3-VL-8B-Instruct | 480 | 488 | 10 | 2 | +1.31 [0.17, 2.64] | 0.1250 |
| InternVL3.5-8B | 468 | 476 | 11 | 3 | +1.31 [0.16, 2.58] | 0.1250 |

Each interval is an individual percentile interval from 10,000 paired resamples of the 484 historical groups, with seed 17. Two-sided sign-flip tests on group sums were adjusted across the three primary contrasts. None met the adjusted 0.05 threshold. The three backbones share observations and decisions. Treating them as independent replications would overstate the evidence.

The gains are concentrated in foot questions (+8, +6, +6). Each model gained two leg questions. Hand predictions were unchanged by design. Removing G, E or S separately cost (3, 3, 3), (5, 4, 4) or (2, 1, 1) correct answers, respectively. **Max**, which replaces S with a unique largest-box fallback, reached 484, 488 and 478 correct answers. The development evidence does not establish an accuracy advantage for restricting that fallback to a single detection.

## When the tools decide for all three backbones

Let $K_i$ count how many of the three systems answer question $i$ correctly. Counting correct responses gives $T=\sum_i K_i$. Counting questions with at least one correct response gives $U=\sum_i \mathbf{1}[K_i>0]$. The difference $T-U$ counts additional correct responses on questions already covered by another system. Computing $U$ uses the answer key. It characterizes the available responses and gives no deployable rule for choosing among them.

| Decoder | 0 correct | 1 correct | 2 correct | 3 correct | $T$ | $U$ |
|---|---:|---:|---:|---:|---:|---:|
| Marked baseline X | 52 | 134 | 134 | 289 | 1,269 | 557 |
| M | 70 | 71 | 54 | 414 | 1,421 | 539 |
| Full | 68 | 63 | 50 | 428 | 1,447 | 541 |
| Max | 69 | 61 | 48 | 431 | 1,450 | 540 |

X marks both candidates when available and falls back to direct prediction with two option orders. Its InternVL prompt explicitly identifies the anatomical sides of the markers. The two Qwen prompts leave them anonymous. Full gained 53, 63 and 62 correct responses over X, yet 16 fewer questions had any correct response. Relative to M, Full gained 26 correct responses across all models and two questions with any correct response. Thus the direction of the change in shared failures depends on the comparator.

![Joint decisions on 38 development questions, broken down by the number of backbones that were initially correct](overrides.svg)

**Figure 1.** Each square represents one question on which a new route supplied the answer. Within these 38 questions all three systems answered before and after intervention. Only 19 questions changed at least one answer. The 571 questions outside these routes kept their predictions.

The three systems using M initially agreed on 26 of the 38 answers. Full corrected six of the seven unanimous errors and overturned one of the 19 unanimous successes. On the 12 questions where the models disagreed, the shared decision was correct nine times. These two strata together explain all 33 individual corrections and seven individual losses. Six questions gained a first correct response and four lost their last one. G caused one of these four losses and E caused three, including the loss of a previously unanimous success. The 38 overrides came from 28 groups. These counts describe a selected set of interventions and provide no estimate of risk on unseen images.

**Cost and scope.** Full reduced image–text inputs per backbone from 624 to 574. It also required detections on 40 more images, 45 more category requests and 28 more crop poses. These counts cannot establish a latency improvement. The direction cue has a further limitation. Of 23 E decisions, 22 addressed a forward predicate. A vertical-order shortcut may explain the observed gain. The present data cannot separate that shortcut from an understanding of the scene in depth.

**What remains open.** This development study identifies a concrete failure mode for shared tools. A local geometric decision can eliminate even a unanimous correct model response. The estimates depend on a historically exposed subset, and the proposed change does not affect hands. A comparison on all 1,107 original questions must retain the 633 direct fallbacks as well as the 474 eligible questions. Only 224 questions satisfy the text conditions for the added routes. Their actual activation and error rates remain unknown. The original benchmark has prior exposure, so that comparison alone cannot establish transfer to a new source.
