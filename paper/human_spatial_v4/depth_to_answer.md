# Do changes in distance regression reach the final answer?

Use this development analysis alongside the [training comparison](view_depth_shape.md), [predefined transfer protocol](../../reports/mq195_photos/protocol.md), [counts](../../reports/mq195_photos/results.json) and [figure](../../reports/mq195_photos/effects.svg). The source photographs and archived question-level predictions remain local.

## Frozen transfer

We applied six distance estimators trained on projected ASPset-510 poses to the same detected shoulder, hip, knee and ankle coordinates in MirrorQA training photographs. Each estimator averaged the continuous predictions of 13 participant-held-out fits before converting the result to an anatomical choice. The preselected joint regression and ordinary regression agreed on every answer in both panels. Both answered 54 of 67 full-image questions and 15 of 18 person-crop questions correctly. Every input yielded a direct decision. The crop panel has historical links to the full-image panel, so we report the panels separately.

The absolute difference between the two pooled outputs had a median of 39.01 model millimetres in the full-image panel. Ten of 871 individual fold outputs changed sign, affecting three questions. None crossed the decision boundary after averaging. In a post hoc decomposition, the component parallel to the ordinary regression vector accounted for 91.8% of the squared shift. This describes a contraction of predicted magnitudes. The photographs lack measured distances, precluding claims about metric calibration.

## What a change of reference can affect

With the joints fixed, a body-relative readout disagreed with the ordinary camera-relative readout on 16 of 67 questions across 13 historical groups. Only the body-relative readout was correct on nine questions, only the camera-relative readout on seven, and both were wrong on four. Choosing between the two readouts cannot repair the shared errors. The observed gain for always using the body-relative readout was 2.99 percentage points, with a group bootstrap interval of [−8.77, 16.39]. These repeatedly inspected training examples provide no independent annotation of the question's intended frame. We use disagreement to measure the scope for an intervention, without treating it as evidence that the intended frame has been recovered.
