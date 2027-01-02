# Cross-person video acquisition and estimator validation

This development note accompanies the [fixed protocol](../../reports/mq188_stream/protocol.md) and [pilot report](../../reports/mq188_stream/README.md). The evaluation uses reference joint projections for localization.

We prepared 1,814 time points from 390 training clips of 13 participants in ASPset-510. For each camera view we used the parameters of the fold excluding its subject. Before scoring, we computed the responses to all nine combinations of two ternary local depth directions, including unavailable observations. Independent CPU and GPU calculations agreed on the signs of all 261,216 margins. This check establishes numerical agreement only.

The pilot reused nine clips of the first participant and added the first two clips of the next participant. For the latter, all 32 ankle-to-knee signs were consistent under horizontal reflection, yet 17 were incorrect. Both signs were wrong in eight of 16 images. The two camera judgments were jointly correct at six of eight time points for both the two-dimensional pose baseline and the local correction. Neither method uniquely solved a time point. Direct ankle comparison solved two of eight, including two of six time points on which it returned both judgments.

No new time point met the prespecified strong-margin criterion. Thus all 13 reversals in this pilot were observations from the first participant already included in the earlier analysis. The cross-person effect of the correction on reversals remains unresolved. The pilot provides a concrete counterexample to treating reflection agreement as sufficient evidence of correct depth order.
