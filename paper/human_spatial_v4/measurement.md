# Which limb fits the question? Executing signed comparisons in body coordinates

*Draft for the SpatialFrame v4 methods paper. This section covers the original whole-frame measurement routes of the pose decoder. The [earlier draft](sections.md) analyzes additional crop-based overrides. Read the [protocol](../../reports/mq167_semantic/protocol.md) and [complete development results](../../reports/mq167_semantic/README.md) alongside the comparisons below.*

## Research question

Suppose one knee is almost straight while the other is flexed. Asking which leg is bent and asking which leg is straight call for opposite comparisons of the same observations. Asking which leg is raised calls for a different observation. All three questions require an answer in the person's own body coordinates. How much does the question contribute once the subject, the body part, the available measurements and permission to use them have been fixed?

## Decoder

We use a frozen controller to translate a supported predicate into a measurement index $j(q)$ and a direction $s(q)\in\{-1,+1\}$. The current implementation uses explicit lexical rules. For the two anatomical candidates $L$ and $R$, let $m_j$ denote a scalar derived from the pose. The anatomical prediction is

$$
\hat y = s(q)\,\mathrm{sign}\!\left(m_{j(q)}(R)-m_{j(q)}(L)\right),
\qquad +1\ \text{denotes anatomical right}.
$$

A measurement requires both values and a difference at least as large as the prescribed margin. For example, knee flexion is measured in degrees with a margin of 10. Being bent and being straight use opposite directions. Leg elevation uses the negative vertical pixel coordinate of the ankle divided by image height, with a margin of 0.035. A missing knee can prevent drawing a leg marker while leaving the ankle comparison valid. Foot elevation uses the heel–toe midpoint. Proximity uses negative distance to a reference landmark. Each executed comparison specifies the two operands, their coordinate system, the direction and a reason to defer if either operand is unavailable.

For a compatible depth query we compare the screen-ordered candidates in two aligned views. Both estimates must agree and yield a nonzero preference. Let $a$ denote the screen-side preference for the nearer candidate and $h=+1$ if the screen-right candidate is anatomically right, with $h=-1$ otherwise. The prediction is $s(q)ha$. The pose measurements above are already in anatomical order, so they receive no second multiplication by $h$. Camera proximity is a proxy for some directional questions. It can disagree with a person's heading or direction of travel.

When direct measurement is unavailable, the frozen system can ask a vision-language model to select a marked candidate, align the two marker assignments and map the selected candidate back to the body. It can also use existing recovery or direct-answer routes. We keep all those decisions unchanged. The experiment isolates a decision within two routes of the existing decoder.

## A controlled test with fixed observations

We use 609 previously studied MirrorQA training questions. The whole-frame geometry route answers 150 and the depth route answers 64. We hold eligibility fixed, including the information about the question already used in routing. Within these 214 questions a comparator knows the route, the body part, the measurement signs and their availability. It learns a priority ordering and a binary direction for each measurement in each of five route-by-part strata. It applies the first available measurement. The geometry route has seven candidate measurements and the depth route also has a camera measurement.

To obtain an exact training optimum, let $S$ contain columns already inspected. Define $U(S,j)$ as the training rows with no available measurement in $S$ and a usable measurement in column $j$. Let $x_{ij}$ be its signed side. We maximize

$$
V(S)=\max_{j\notin S}\left[V(S\cup\{j\})+
\max_{d\in\{-1,+1\}}\sum_{i\in U(S,j)}\mathbf{1}\{d x_{ij}=y_i\}\right].
$$

The value is zero when all columns have been used. Each newly answered row is removed regardless of direction, which makes the remaining value depend only on the chosen subset. We verify the optimum by enumerating every ordering. We fit on three folds and evaluate on the remaining fold, rotating through four folds grouped by question text, image and source. Our hand-written decoder has prior exposure to this development setting. The folds protect the comparator's evaluation from direct access to its held-out outcomes. They cannot provide an independent test of the decoder.

## Results and scope

| Questions | Count | Fixed list learned out of fold | Signed question rule | Corrected | Lost | Difference in percentage points [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Measured | 214 | 152 | 189 | 47 | 10 | +17.29 [9.55, 25.82] |
| Geometry | 150 | 103 | 138 | 40 | 5 | +23.33 [13.42, 33.55] |
| Depth | 64 | 49 | 51 | 7 | 5 | +3.13 [−7.55, 14.55] |
| Excluding feet | 81 | 54 | 69 | 21 | 6 | +18.52 [6.17, 30.86] |
| Excluding upward geometry | 127 | 77 | 107 | 40 | 10 | +23.62 [11.02, 36.84] |

The signed rule answered 88.32% of measured questions correctly, compared with 71.03% for the trained list. The 37-question difference corresponds to 6.08 points [3.18, 9.38] on the original 609 questions. All other decisions were unchanged. The same 214 predictions served three backbones, so the difference is one paired observation per question. We resampled the corresponding linked groups 10,000 times, keeping predictions fixed. There were 174 groups for the measured subset and 484 for the original cohort. Each variant retains 574 image-text inputs per backbone, 609 full-frame pose calls and 134 depth views across the cohort. A control that always uses the original column order and the positive direction reached 158, exceeding the fitted list. Even a single list per stratum optimized directly on all 214 outcomes reached at most 173 in this restricted family.

**What did direction contribute?** A [post hoc analysis](../../reports/mq167_semantic/direction.md) supplied the same question-derived direction to both procedures. With the original column order, correct responses rose from 158 to 178. Switching from that order to predicate-specific measurement selection increased the count from 178 to 189, with 12 corrections and one loss. Selecting the requested measurement while always taking the positive direction gave 165. The effects of measurement and direction depend on the intervention order.

A separately cross-fitted fixed list given the question direction reached 176. The signed rule gained 13 questions over this control, or 6.07 points on 214 [1.28, 11.32]. The gain was zero on 133 foot questions, positive on 12 hand and 69 leg questions, and negative by one question on the depth route. An oracle given both the direction and all reference answers reached 190, including 14 of 14 leg-depth questions compared with 9 for the signed rule. This oracle is a bound for its own rule family. These results support using the joint measurement and direction rule in this setting. They leave open how much measurement selection alone contributes on new sources.

**Limits of the claim.** The 25 shared errors on the measured subset include 13 on depth questions. A correct final side cannot certify the underlying subject, landmark identity, action or viewpoint. The [historical full-benchmark run](../../reports/mq149_full/README.md) evaluated the entire pipeline under a different protocol. Its three gains of 8.22, 9.39 and 9.94 points over single-pass answering include several other interventions. Neither those gains nor the present replay establish a new training method, reliable recovery of 3D heading, or transfer to unseen data.
