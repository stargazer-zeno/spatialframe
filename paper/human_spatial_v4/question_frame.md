# Question wording and geometric measurement

This development note accompanies the [method draft](sections.md). The [protocol](../../reports/mq196_route/protocol.md) fixes the only primary comparison before scoring. Neither diagnostic below updates the original benchmark results.

**Question-only selection.** We froze two predictors of which foot leads, one along the body axis and one along the camera axis. We asked Qwen3.5-4B to select the intended interpretation from a question with side words masked and answer options removed. Both menu orders selected the body axis for all 62 distinct texts. On the 67 full-image training questions, routing and the fixed body predictor therefore gave identical answers, including nine correct responses among the 16 cases in which the predictors disagreed. Adding motion and insufficient context as alternatives produced an order conflict in every case and sent all questions to the original method. The historical labels measure answer correctness. They do not identify the intended frame.

**Measurement with known axes.** On ASPset-510 training poses, we held out each subject and evaluated the two frozen predictors on known two-dimensional joint projections. Among views with both absolute offsets at least 100 mm, the camera prediction alone was wrong on 17,027 of 59,639 views with opposing target signs (28.6%) and 11,608 of 75,865 with matching signs (15.3%). The corresponding body-only errors were 3,294 and 1,671. Views share subjects and time points. These descriptive counts identify a weakness in estimating depth even when the evaluation axis is specified. They cannot determine the cause of errors on MirrorQA.

See the [counts, controls and limitations](../../reports/mq196_route/README.md).
