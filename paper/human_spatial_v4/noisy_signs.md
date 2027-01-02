# Noisy local depth cues under a change of viewpoint

This draft records the [controlled skeleton experiment](../../reports/mq184_noise/README.md). It distinguishes an information gain from a change in how the predictor is fitted.

## Two local comparisons

Given the same pose, can one infer which ankle is closer to the camera and which is ahead along the body's forward axis? We keep the body predictor fixed. A separate residual predictor adjusts the camera margin using the sign of ankle depth minus knee depth on each leg. Each observed sign multiplies a constant and 16 standardized pose coordinates. Missing comparisons contribute zero. We fit all 34 coefficients by ridge regression on 12 people at a time, recomputing baseline residuals using only the parameters of that fold. Evaluation uses the remaining person. A predictor sees one view at a time.

For an information control, we derive both signs from the same ASPset-510 training skeletons used to define the targets. We retain each sign with probability 0.75 and flip retained signs with probability 0.20. These are experimental settings. Real photo error rates are unknown. We compare clean training with training under the exact expected squared loss of this observation model. For a true sign s, the first moment is 0.45s and the second moment is 0.75. We use the product of first moments only for cross-leg terms. All methods share the same test states. We average binary outcomes over those states before averaging over people.

## A change in joint success

Our primary group contains 17,647 simultaneous pairs from the outer cameras in which camera order reverses. All four reference margins have magnitude at least 100 mm. Success requires both orders to be correct in both views. The 2D predictor achieved 30.30% person-averaged success. Adding the noisy comparisons gave 49.45% with clean training and 47.16% with noise-aware training. The difference of −2.29 percentage points favored clean training in 12 of 13 people. The 95% person-resampling interval was −3.23 to −1.41. The training folds overlap, so we treat this interval as a sensitivity analysis. Simply multiplying the clean correction by 0.6 yielded 47.30%.

Across the 35,294 camera decisions in this group, expected individual hits increased by 174.6 with noise-aware training. Yet the expected number of pairs with two camera hits fell by 374.9. Pairs with exactly one camera hit increased by 924.5. On the 20,125 strong pairs with unchanged camera order, noise-aware training gained 6.15 points over clean training. Pooling all 81,097 time points gave a 3.58 point advantage, concealing the loss precisely where camera order changes.

The experiment establishes the value of conditional local information under simulated errors. It leaves two questions open. Can a depth estimator recover the comparisons from photographs? And does using these cues help answer questions that can refer to the camera, the person or a direction of motion?
