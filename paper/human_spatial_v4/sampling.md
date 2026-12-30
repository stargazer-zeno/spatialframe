# Body-relative spatial reasoning · Where is depth sampled?

Working text for the [transfer analysis](transfer.md), based on the [archive check](../../reports/mq169_external/README.md). This diagnostic concerns stability under a change of location. No additional reference answers were used.

## Location sensitivity within a body part

Full compares depth at the midpoint of the knee and ankle for a leg and the midpoint of the heel and toe center for a foot. It ranks the two body sides both in the original image and in the horizontally flipped view, mapped back to the original image grid. A depth decision requires a nonzero margin with the same sign in both views. This consistency check holds the sampling location fixed relative to the limb.

To see whether the choice of sampling point matters, we replayed 67 depth requests from the MirrorQA training archive. We used the knee for a leg and the ankle for a foot, keeping the depth maps, pose estimates, minimum separation, question polarity and two-view rule fixed. Each pair was ordered afresh in the image, then mapped back to anatomical order. We also measured the depth differences directly in anatomical order as an implementation check.

Of the 64 accepted midpoint decisions, 54 retained their direction, five reversed and five lost support. Among the other three requests, two gained a decision. Of the 59 requests answered at both locations, 54 agreed. Location sensitivity therefore persists even after enforcing agreement across image views. Agreement does not indicate which decision is correct. Neither endpoint was selected by an evaluation score.

A source such as [Relative Depth LSP](https://data.caltech.edu/records/4jfvz-7bg10) provides human comparisons of joint distances to the camera. Such comparisons could isolate a particular step in the method. They cannot establish the accuracy of midpoint measurements, answer questions about a subject's own forward direction, or evaluate the full question-answering procedure. A separate test would be required to determine whether disagreement within a limb predicts mistakes after controlling for depth confidence.
