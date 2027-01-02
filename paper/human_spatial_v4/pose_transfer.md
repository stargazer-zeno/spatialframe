# Does cross-view consistency change decisions on photographs?

This development note connects the [multi-view geometry experiment](frames.md) to a [frozen transfer analysis](../../reports/mq181_transfer/README.md). It concerns previously inspected MirrorQA training records. The [original evaluation](../../reports/mq149_full/README.md) is unchanged.

## Transferring an anatomical comparison

We extracted the projected shoulders, hips, knees and ankles from archived poses for 67 full-image requests and 18 requests with a previously selected person box. The two sets have 54 and 13 historical groups respectively. We standardized the quadratic features with each ASPset training fold's own moments and averaged the 13 continuous predictions after restoring their intercepts. A positive margin favors the anatomical right ankle. We applied question polarity once. We froze the votes before replaying prior correctness masks. Neither fitting nor threshold selection used these answers.

The supervised and body-consistent regressors gave identical answers on every item. Both scored 56/67 and 17/18 with no fallback. No group contributed a nonzero paired change. The resulting point interval reflects the empirical absence of discordant decisions and provides no population equivalence guarantee. The median absolute changes in the predicted margins were 9.55 and 10.60 mm in the source regression units. The photographs have no corresponding metric depth references.

## Separating the ordering rule from its training objective

Against the existing system with Qwen3.5-4B, either regressor recovered 11 answers and lost 8 on the full-image subset. The net changes were +3 on 15 torso-related questions, +5 on 28 steps and −5 on 24 board-related items. These are descriptive language categories. We lack independent annotations of intended movement and equipment orientation. On the 61 requests also covered directly by the original candidate-based 3D projection, both the regressor and the projection scored 51, with seven unique successes each. At matched ankle locations, among 64 common decisions, the regressor scored 53 and the projection 49. On the second set, each 3D comparison scored 14/14 directly and retained four correct fallback votes. The regressor scored 13/14 on each of these common subsets.

The small change in multi-view geometry accuracy has no observed decision effect here. Differences from the existing system are shared by both training objectives. The repeated use of these records, small subsets and partial source overlap preclude an independent generalization claim. Our next diagnostic isolates which orderings remain ambiguous under identical image projections.
