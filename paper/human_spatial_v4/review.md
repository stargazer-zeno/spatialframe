# Do independent visual reviews improve a shared spatial decision?

Working appendix for the [pose decoding study](README.md). The [allocation protocol](../../reports/mq175_review/protocol.md) and [archived measurements](../../reports/mq175_review/README.md) specify the intervention and cost accounting. This is a development analysis on historically exposed MirrorQA training data.

A pose decoder can commit a single answer for several models. This coupling makes simultaneous failure a poor proxy for the accuracy of a deployable rule. We replayed 609 questions from 484 linked groups. For 322 shared tool decisions, each model either retained the tool answer or replaced it with its archived visual prediction. The three original predictions remained unchanged on the other 287 questions. We counted a majority only when two or more models explicitly selected the same side.

For each question we enumerated three assignments. In the synchronous schedule all three models reviewed twice and together retained the tool once. In the staggered schedule each pair reviewed once, leaving the third vote with the tool. This preserves the complete multiset of inputs, token counts, and responses for each model on each question. We averaged over assignments before interpreting the results. A paired group bootstrap resampled the original groups, preserving each question's repeated allocations.

|Schedule|Majority correct per 609|No correct model per 609|Inputs per round across models|
|---|---:|---:|---:|
|Original pose pipeline|478.00|68.00|1,722|
|Synchronous review|442.67|57.33|3,010|
|Staggered review|455.67|37.00|3,010|

Staggering increased majority accuracy by 2.13 percentage points over synchronous review (95% grouped bootstrap interval 1.14 to 3.17). It nevertheless lost 22.33 correct majorities per round relative to the original pipeline. Compared to retaining the tool, the staggered schedule recovered 47 and lost 114 across the three assignments. One reviewer alone can reduce the number of simultaneous misses even when the other two votes guarantee an unchanged majority.

**What drives the difference?** With three explicit reviewer responses, exactly two opposed the tool on 59 questions. The tool was correct on 52. Synchronizing overrules the tool twice and staggering once in this stratum, yielding 45 extra correct majorities for staggering. All three reviewers opposed the tool on 32 questions, of which the tool solved 19. Staggering then yields six fewer correct majorities. Rows with an abstention contributed zero net change and remained in the denominator. These counts reconstruct the entire observed gain. Agreement among reviewers alone provides insufficient evidence for reversal.

When the first reviewer agreed with the tool, the second review could be skipped without affecting the majority. This removed 640 of 1,932 additional two-input reviews. The resulting total of 7,750 image-text inputs across three allocations still exceeded 5,166 for the original pipeline. These are accounting results from recorded inputs. Latency and performance on independent sources remain open questions.
