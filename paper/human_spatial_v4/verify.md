# Does candidate verification improve human-centric action grounding?

*Development analysis for the SpatialFrame v4 methods paper. Read with the [frozen decoder](sections.md) and [MQ176 report](../../reports/mq176_verify/README.md). All observations come from previously used MirrorQA training questions.*

## Causal contrast and its limits

A model can find the hand that holds a cup and still misidentify the person's anatomical side. Conversely, two errors can cancel. We isolate an intervention on the first operation by keeping the pose, ordered pair of candidates and mapping to anatomical sides fixed. We compare two ways to obtain the screen location of the requested limb. The intervention changes the instruction, output vocabulary and decoding rule together. The final anatomical answer alone provides no direct supervision for the intermediate grounding decision.

We used the 223 questions that the frozen decoder routed to its original two-marker branch. The other 386 predictions were held fixed. In the first rendering, red marks the screen-left candidate and blue marks the other. The second rendering exchanges the colours. The colour selector L subtracts the second blue-minus-red margin from the first and divides by two. The verifier R asks whether the limb marked in red answers the original question. Its screen-right margin is the second yes-minus-no score minus the first. Both methods process two images per intervened question. R adds one input token per image. The blue verifier reverses the subtraction. All variants use the same anatomical mapping once.

## Paired changes on the training archive

| Model | Colour selection | Red verification | Fixed / harmed | Change in percentage points, 95% grouped interval |
|---|---:|---:|---:|---:|
| Qwen3.5-4B | 482/609 | 490/609 | 21 / 13 | +1.31 [−0.64, 3.28] |
| Qwen3-VL-8B-Instruct | 486/609 | 496/609 | 25 / 15 | +1.64 [−0.33, 3.60] |

We used the concurrent colour run for both comparisons because its predictions differed from the archive on one and four questions, respectively. We resampled 484 linked groups 10,000 times. Exact two-sided group sign flips with Holm correction across the two primary comparisons gave adjusted p = 0.308 for each. Both models gained on hand questions, while their net changes on the 16 leg questions were −4 and +2. Questions missed by both models decreased from 92 to 81. This joint count describes error overlap and assumes no access to a selector at deployment.

As a control, blue verification gained 11 questions per model over L. Combining both target colours doubled the number of inputs in the affected branch and matched or trailed the blue control. Red and blue verification disagreed on 15 and 23 questions. Their disagreement exposed only 10 of 49 and 14 of 55 errors made by the concurrent colour selector. A shared preference for a salient candidate could survive a change of target colour. A [planned within-image intervention](../../reports/mq176_verify/next.md) varies both the question and the marker location to test this explanation. These development results do not establish a reliable improvement or transfer to an independent source.
