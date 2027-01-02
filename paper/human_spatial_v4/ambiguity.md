# When can a projected pose determine front and back?

This mechanism analysis follows the [frozen transfer study](pose_transfer.md). It tests identifiability under an explicit observation model. See the [protocol](../../reports/mq182_ambiguity/protocol.md) and [results](../../reports/mq182_ambiguity/README.md). All observations come from ASPset-510 training annotations.

## A constrained ambiguity test

We hold camera calibration, 3D knees, shank lengths, torso and anatomical side labels fixed. Each ankle must lie on its image ray and on a sphere centered at the corresponding knee. If the measured ankle is a and the knee is k, reflection about the foot of the perpendicular from k to the ray gives the other root. For unit ray u the reflected point is 2u(uᵀk) − a. Combining the two roots per leg gives up to four alternatives including the measured pose. For each view we compare the signs of the left minus right ankle depth and the right minus left ankle displacement projected onto the hip-defined forward axis. A view is resolved only if the measured pose survives and every surviving candidate has the same nonzero sign on each axis.

We solve each camera separately. Pairing is solely for scoring. We do not require alternative legs to agree across views, touch the ground or obey full articulation constraints. The analysis therefore concerns a restricted set of observations and constraints. More image evidence could eliminate candidates, whereas uncertainty in the knees or body axis could introduce new ones.

## Why local order matters

Among 17,647 synchronized pairs selected for reversed camera order and absolute margins of at least 100 mm on both axes, only 1,387 pairs resolved both views. Revealing the signs of ankle depth relative to the corresponding knee for both legs in each image increased this to 17,597. The increase was 91.86 percentage points pooled and 91.97 points with equal subject weights. Of the 35,294 individual views, 11,672 retained multiple geometric configurations with the exact signs. Only 50 retained multiple answer combinations. Resolving an ordering can require less information than reconstructing a pose.

The [frozen single-view model](frames.md) made camera-order errors on 10,357 of 18,233 ambiguous observations and 1,388 of 17,061 unambiguous ones. The error gap persisted for absolute margins of at least 200 mm. The association may also reflect pose and viewpoint differences. The geometry calculation does not explain individual mistakes.

## Risk under noisy local signs

We enumerated all 16 sign corruption patterns per pair. With independent 10% corruption per sign, 65.42% of pairs retained the measured configuration and had unique orders in both views. Another subset gave the right orders after losing the measured configuration. Overall, 8.91% produced unique but incorrect orders. This scenario illustrates why checking uniqueness alone is unsafe. Neither these corruption probabilities nor the conditional bound measure performance on photographs. Practical inference must obtain useful local estimates and tolerate missing cues without access to true knee geometry.
