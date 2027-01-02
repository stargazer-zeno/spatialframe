# Do local depth corrections transfer to photographs?

Draft results for the [frozen photo transfer experiment](../../reports/mq185_photo/README.md). We evaluate how predictions change on previously studied training questions. The photographs have no independently verified joint depths.

We transferred the frozen residual predictors to 67 full-image MirrorQA training questions from 54 historical groups. The input comprised eight normalized joint locations and up to two local depth comparisons. On each leg we retained the ankle-to-knee order only when the original and horizontally reflected estimates agreed after alignment. Both signs were available on 60 questions, one on six and neither on one. We corrected each fold's continuous camera margin before averaging across folds. We left body order unchanged.

The noise-aware predictor answered 53 questions correctly, compared with 51 under clean training. Its two changed answers came from two groups, both in its favor. The difference was 2.99 percentage points with a group-resampling interval of 0.00 to 7.69 and a two-sided group sign-flip probability of 0.50. The uncorrected camera head answered 54 questions correctly. Each correction recovered three errors. Clean training introduced six errors and noise-aware training introduced four. Thus the entire advantage over clean training came from avoiding two harmful changes.

A direct comparison of the same two ankles gave a result on 65 questions. On this intersection, direct depth, the corrected camera head and the original camera head gave 47, 51 and 53 correct answers, respectively. Swapping the two leg inputs changed ten decisions with five wins on each side. On a separately filtered set of 18 person boxes, the noise-aware head, direct ankle depth and the body head gave identical answers, with 17 correct. These observations provide little evidence for an incremental benefit from leg-specific correction.

We kept the original system fixed. Measuring whether the image cues recover real depth order requires synchronized images and 3D references, since the questions can refer to the person or to the direction of motion.
