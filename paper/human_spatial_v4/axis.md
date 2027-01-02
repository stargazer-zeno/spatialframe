# Do camera depth and body-relative order agree?

Draft diagnostic for the [human laterality method](sections.md). Use with the [frozen analysis](../../reports/mq172_axis/protocol.md) and [counts](../../reports/mq172_axis/results.json). This analysis measures agreement with an anatomical proxy on the ASPset-510 training split. It makes no claim about answering unseen questions.

## Same pose, different frames of reference

Consider the vector d from the anatomical left ankle to the right ankle. Camera order uses C = d·n, where n points toward the camera along its optical axis. Body order uses B = d·F. We construct F by normalizing the cross product of the pelvis-to-neck vector with the left-to-right hip vector. As a reference baseline, retain the sign of C for a person facing the camera and reverse it otherwise. We also obtain the facing sign from the projected torso and shoulder line. Each baseline has access to annotated ankle depth and side identity, including the one using projected shoulders.

We studied 81,097 synchronized poses from 13 people and 390 clips, with three calibrated views per pose. Requiring both |B| and |C| to reach 100 mm retained 135,504 of 243,291 views. The simple camera rule agreed with the hip-frame proxy on 75,865 views (55.99%). Correcting its sign by hip orientation recovered 45,377 agreements at the cost of 10,865, reaching 81.46%. With one frame per second per clip, agreement rose from 1,683/3,014 to 2,437/3,014. The net change was positive for each person at both sampling rates. On the 107,787 views excluded by the margin condition, the same correction only raised agreement from 56.59% to 57.54%.

## What the sign rule misses

Back views contributed 29,432 of the 34,512 net additional agreements. Of the 25,127 disagreements after hip correction, 19,096 involved side views (|F·n| < 0.5). Even when the hip and shoulder axes agreed on the target order and both cleared the margin, 18,028 of 46,105 such side views disagreed with the corrected prediction. With s = F·n, the identity B = sC + d·(F − sn) explains the limitation. A facing sign recovers the sign of the first term alone. The second term can outweigh it.

Using projected shoulder orientation to correct the camera rule yielded 115,250 agreements (85.05%), including 167 unavailable predictions in the denominator. The analogous 3D shoulder correction reached 116,233 (85.78%). Both are sensitivity analyses. The inexpensive orientation rule warrants direct comparison with full 3D reconstruction on predicted joints and depth.

Repeated views and nearby poses are dependent. Ankle positions do not specify motion intent. Membership in the main subset uses the reference margin, and the hip correction shares orientation information with the reference. These estimates describe geometry under annotated inputs. The separate [image experiment](../../reports/mq172_axis/next.md) tests whether these distinctions survive perception errors.
