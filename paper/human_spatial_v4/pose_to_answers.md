# Do better paired-view scores carry over to photo questions?

This draft summarizes [MQ210](../../reports/mq210_transfer/README.md) for the human spatial reasoning paper. Both photo samples were used during development.

## Transfer with the pose and question fixed

We transferred the final checkpoints of all thirteen subject-held-out models trained on ASPset-510 to archived MirrorQA training poses. For each question, we held the detected person, the eight 2D joints, the direction implied by the wording, and the fallback answer fixed. We averaged signed predictions across folds before converting them to an anatomical side. The prespecified contrast compared the jointly trained network's direct body-order prediction with the earlier regression model.

On 67 full-image questions in 54 historical groups, the new model answered 57 correctly and the previous model answered 56 correctly. The one correction yielded a difference of 1.49 percentage points (95% group bootstrap interval 0.00 to 4.60, two-sided group sign permutation p = 1). Among 18 questions with a designated person box, the new model lost one correct answer (16 versus 17). The two changes involved distinct images of board sports from the same historical group. Removing that group left the models tied at 54/63 and 15/15. The two samples cannot be treated as independent replications.

## What remained unresolved

The body-order head trained only on distances produced the same answers as the joint model's direct body-order output on every eligible photo. Recovering 3D joints and projecting the ankle displacement onto the body's forward axis corrected one full-image answer and spoiled one relative to the direct output. Improved paired-view results on the training videos provided little evidence of improved question answering here.

The direct body and camera outputs disagreed on 16 of the 67 full-image questions. Ten matched the recorded answer only under body ordering and six only under camera ordering. Both missed four questions, three of which the existing system answered correctly. Even retrospective selection between these two outputs therefore covers at most 63 of 67 questions. The same ceiling applies to the earlier regression model. This calculation uses correctness information solely for analysis. The photographs lack independent annotations of the intended coordinate frame or 3D joint ordering.
