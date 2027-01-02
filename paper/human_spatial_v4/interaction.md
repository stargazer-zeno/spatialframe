# Separating sensitivity to the question from sensitivity to the marked limb

*Development analysis for the SpatialFrame v4 method. This section interprets the [four-cell experiment](../../reports/mq177_interaction/README.md) following the [verification study](verify.md). It uses the same previously exposed MirrorQA training questions.*

## Do the gains require both the right question and the right marker location?

Consider an image in which the model must identify the hand holding a cup. Asking about a marked hand individually may help the model find the requested action. It might also change which hand the model tends to select regardless of the action. We therefore held the photograph, pose and anatomical mapping fixed while replacing the question, moving both rings vertically, or doing both. Each replacement question came from a different image and source group in the same fold and concerned the same body part. We measured agreement with the original answer throughout. A replacement question may have no answer in the photograph.

Of 223 questions with paired markers, 21 lacked a valid displacement and four lacked a donor. The 198 remaining questions included 151 hand, 31 foot and 16 leg questions. We reused the original responses and acquired the other three cells on both backbones. Differences in the unperturbed cell reuse the previous experiment and do not constitute a replication.

Let D denote the per-question difference in original-answer matches between verifying the red ring and selecting a colour. We contrasted the change in D under question replacement at the original positions with the same change at displaced positions. Each term in the table is a net count relative to colour selection. The interaction is the first column minus the second minus the third plus the fourth, expressed in percentage points over 198 questions.

| Backbone | Original | Replace question | Move rings | Both | Interaction and 95% interval |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | +9 | −5 | +12 | 0 | +1.01 [−9.84, 10.80] |
| Qwen3-VL-8B-Instruct | +9 | +9 | −2 | −1 | +0.51 [−10.49, 11.18] |

The original gain arose from 20 corrections and 11 regressions on 4B, and 22 corrections and 13 regressions on 8B. On 4B, the advantage in question sensitivity was almost as large with displaced rings as with the original markers. On 8B, replacing the question preserved the full nine-match advantage at the original locations. Neither pattern establishes improved grounding of the requested action in the marked limb.

We resampled 49 donor-linked groups 10,000 times. Exact two-sided group sign flips gave Holm-adjusted p = 1.00 for both prespecified comparisons. Both estimates changed sign under removal of individual groups, and both intervals admit substantial positive and negative effects. Blue verification produced larger point estimates with intervals spanning zero. Averaging both colours produced small negative estimates. Restricting the comparison to the 151 hand questions changed the direction across models. We retain the original decoder and treat verification as an experimental alternative.

Moving the rings leaves the real limbs visible. A model could still answer by identifying an action from the full scene, and a transferred question could still describe part of that scene. The interventions test behavioural dependence on the prompt and markers. They cannot isolate the model's internal representation, directly score limb identity, or establish transfer to independent data.
