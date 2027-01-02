# Can reconstructed joints improve decisions about the same person?

This draft reports the [MQ209 comparison](../../reports/mq209_lifting/README.md) for the human spatial reasoning paper. The protocol supplies the reference frame for each query. It evaluates the visual measurement needed after that choice.

## Two questions about one pose

A person may step forward with the right foot while the left foot is closer to the camera. To distinguish these relations, we predict ten pelvis-centered 3D joints and two scalar distances from eight 2D joints. The body score projects the right-minus-left ankle displacement onto the forward axis defined by the trunk and hips. The camera score uses the negative depth component of that displacement. The same network also predicts both scores directly. This within-network comparison holds the representation, training examples and supervision fixed.

We used three previously examined samples from the training portion of ASPset-510. Each of 13 people contributed 21 pairs of synchronized views. Each prediction used one view and a model trained with that person excluded. A pair counted as correct only when the model answered both questions correctly in each view. We resampled people to account for dependence among pairs from the same person.

## Results and limits

With automatic pose estimates, the reconstructed joints yielded 111 correct pairs out of 273. Direct outputs from the same network yielded 109. Reconstruction recovered 17 pairs and lost 15. The difference was 0.73 percentage points (95% person bootstrap interval −1.83 to 3.66, two-sided sign permutation p = 0.836). On 72 pairs with a clear reversal of camera ordering, both approaches succeeded on 24. Supplying the correct query type helped relative to swapping the geometric outputs (111 versus 52). The experiment leaves open how to infer that type from an image and a question.

The earlier regression model solved 84 pairs. A neural model trained on the two distances alone solved 105. The earlier model also differed in target scaling and optimization. These contrasts provide limited evidence for a separate contribution from joint supervision or an explicit geometric computation.

As a diagnostic, we replaced one predicted quantity at a time with its motion-capture value. Correct body ordering in both views rose from 185 to 197 pairs when we replaced the ankle displacement and fell to 166 when we replaced the forward axis. The two predictions may have compensating errors. A replacement combines quantities from different sources, so this analysis cannot establish which estimation error caused a given failure. These development results do not update MirrorQA accuracy.
