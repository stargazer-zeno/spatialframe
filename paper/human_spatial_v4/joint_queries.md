# Changing the queried joint can help and hurt

This draft records a [controlled test](../../reports/mq211_joint/README.md) of whether a single predicted skeleton supports different spatial questions. Both the body frame and the joint to compare were supplied. The model received 3D supervision for all ten joints, including the knees. Its two directly supervised distances concerned the ankles.

## Transferring a relation

For each of 273 synchronized pairs from the ASPset-510 training split, we asked which knee was farther forward along the body axis and which was closer to the camera. Each view was processed independently by a model trained on the other twelve people. The main comparison held the predicted skeleton fixed and changed the joint pair used to compute the two distances. The baseline reused the geometric ankle answers for the knee questions. Success required both answers to be correct in both views.

Using the reconstructed knees solved 90 pairs, compared with 95 for copying ankle answers. The former recovered 15 pairs and lost 20. The paired difference was −1.83 percentage points (95% person bootstrap interval −6.23 to 2.20, two-sided sign permutation p = 0.539). A second model directly supervised on knee distances and joint coordinates solved 91 pairs with its distance outputs. Training only on the knee distances solved 94. These results give limited support for either form of specialization on this development sample.

## Distinguishing a correct change from an unnecessary one

A post hoc decomposition revealed opposing effects. On the 90 pairs where the correct side changed at least once between ankle and knee questions, recomputation solved 21 pairs and copying solved 14. On the other 183 pairs it solved 69 and copying solved 81.

Among 106 individual views requiring a change in body order, the frozen geometry changed sides correctly nine times and reversed both answers seven times. It switched sides unnecessarily on 42 of 440 views with unchanged body order. Knee-specific training increased correct changes to 16, with 11 reversed changes and 68 unnecessary changes. Scoring only cases requiring a different answer would miss much of this cost. The experiment supplies the query type and uses previously examined training images. It leaves open how to select the appropriate measurements from a natural language question.
