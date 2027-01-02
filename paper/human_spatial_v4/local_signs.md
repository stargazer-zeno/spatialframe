# Can we measure both local signs consistently in photographs?

This development analysis tests a practical assumption behind the [conditional geometry result](ambiguity.md). We reuse archived depth predictions on MirrorQA training images. The [protocol](../../reports/mq183_signs/protocol.md) fixes one person's pose and compares the original depth map with the map estimated after reflection, returned to the original image coordinates.

## Repeatability and preference

We take the difference between the median depth at the ankle and the median depth at the ipsilateral knee. The square window radius is one percent of the image's shorter side. Both anatomical signs must be nonzero and individually agree across views. In 67 full-image requests from 54 historical groups, this held for 60 (89.55%, grouped bootstrap interval 81.36–96.20%). Each leg separately agreed on 63. Six requests gave one stable sign and one gave neither. All losses were conflicts. Of 60 stable pairs, 39 had the same sign on both sides. On the 22 requests with opposite signs in the original, the correct anatomical pairing reproduced 21 ordered patterns, while exchanging reflected legs reproduced none.

Pairing each original with other reflected photographs in the same action category but a different group gave 27.93% expected agreement, averaging donors within request first. The observed excess was 61.62 percentage points (grouped interval 51.50–70.58 points). A fixed cyclic displacement gave 23 matches against 56 for the original pairing on 63 comparable requests. In a second, selected-person panel, 14 of 18 reproduced both signs, with only two stable opposite-sign cases. This panel includes related sources.

## A limit on transfer

Moving both sample points inward by one quarter of the segment length retained the original stable pattern for only 45 of the original 60 successes. Five remained internally consistent with a changed pattern and ten lost coverage. Four previously uncovered requests became stable. Agreement therefore depends on the measurement location. The local signs also offered slightly less joint coverage than ordering both ankles and both knees across sides (60 versus 62). The contrast with mismatched photographs is evidence of image-specific repeatability. Shared depth errors and fixed pose errors remain possible. There is no direct assessment of local depth correctness or question-answering accuracy here. The [next experiment](../../reports/mq183_signs/next.md) models missing and flipped observations explicitly.
