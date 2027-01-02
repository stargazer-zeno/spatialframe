# Does a 3D body frame help on real images?

Development analysis for the [human laterality method](sections.md). Read alongside the [annotated pose diagnostic](axis.md), the [predefined comparison](../../reports/mq173_rgb/protocol.md) and the [full counts](../../reports/mq173_rgb/results.json).

## Separating a facing sign from a 3D ordering

We kept the predicted person, candidate locations, left–right correspondence and question polarity fixed on 67 MirrorQA training requests. The original system used relative depth. We ran a second estimator, Depth Pro, on each original image and its horizontal reflection. We restored the reflected map to the original raster before sampling. For each view we used its own estimated focal length to lift both candidates, both shoulders and both hips into camera coordinates. The normalized cross product of the hip-to-shoulder midline and the anatomical left-to-right shoulder vector defined a forward axis. The input joints were predictions. The procedure did not use the annotated 3D skeletons from the preceding analysis.

Our primary comparison used identical depth maps. One rule reverses camera order according to a facing sign estimated from projected shoulders and the torso. The other projects the full candidate displacement onto the reconstructed body axis. We required matching, nonzero predictions from both views and otherwise used the same cached candidate-marker response. The views share image content, so agreement can include correlated errors.

## Paired evidence

The two rules issued stable tool predictions together on 60 requests. They disagreed on 12 requests from 12 linkage groups. The 3D rule corrected eight errors and introduced four. On all 67 requests including fallback, correct counts rose from 49 to 54 for Qwen3.5-4B, from 50 to 54 for Qwen3-VL-8B and from 49 to 56 for InternVL3.5-8B. A paired bootstrap over the 54 historical groups yielded respective 95% intervals of [−3.08, 18.06], [−4.17, 16.67] and [−1.52, 21.67] percentage points. All three models share the same tool votes.

The stronger comparison to the original pipeline was less favorable. Its correct counts were 53, 53 and 52. The 3D rule used six marker fallbacks per model, compared with three for the original rule. Among 59 jointly covered cases it corrected ten errors and introduced eight. Replacing the depth estimator alone reduced correct counts by two, one and one. Predictions made by the 2D and 3D facing-sign rules on the new depth maps coincided. The effect required the transverse displacement term in the 3D rule.

## Limits of the anatomical proxy

The 3D rule and the 2D correction each won four of eight disagreements among estimated side views. The anticipated advantage for side views did not materialize. Relative to the original camera rule on jointly covered requests, there were four gains and one loss for body-related wording, six gains and two losses for steps, and five losses without a gain for board-related wording. These groupings use question cues. Neither the person's travel direction nor the front of a board is directly annotated. We therefore retain the original method and treat the distinction between bodily and action-related frames as a [transfer hypothesis](../../reports/mq173_rgb/next.md). These data have extensive historical exposure and provide no independent estimate of generalization.
