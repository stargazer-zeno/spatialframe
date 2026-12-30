# Does anatomical depth order depend on where we sample a leg?

*This appendix links the [sampling analysis](sampling.md) and the [inspection experiment](warning.md) to a geometric diagnostic on the public [ASPset-510](https://github.com/anibali/aspset-510) training split. See the [fixed protocol](../../reports/mq171_segment/protocol.md) and [per-camera and subject counts](../../reports/mq171_segment/results.json).*

The pose decoder represents each lower leg by the image midpoint between its projected knee and ankle. A change in depth order along the two legs can happen even with accurate 3D joints. To isolate this effect, we used camera calibration and reconstructed joint positions for 13 participants in 390 clips. We measured which anatomical side was closer to the camera at the knee, ankle and projected midpoint in each of 243,291 frame–camera observations. We did not use images, surface depth or question labels.

**Projected and physical midpoints.** Let $K$ and $A$ denote positive axial depths of the knee and ankle on one side. For a point at fraction $t$ along the 3D segment from knee to ankle, its fraction along the image segment is $tA/((1-t)K+tA)$. Setting the image fraction to one half yields $t=K/(K+A)$ and depth $H=2KA/(K+A)$. The physical midpoint instead has depth $M=(K+A)/2$. Their difference is $(K-A)^2/[2(K+A)]$. The two definitions led to different side orderings in 77 observations.

**An endpoint disagreement does not imply a midpoint disagreement.** The bilateral axial depth difference at a common 3D fraction is affine in that fraction. Opposite endpoint signs imply a crossing. For image interpolation the corresponding affine quantity is inverse depth. We therefore counted each comparison separately.

| Comparison and restriction | All observations | First frame per second |
|---|---:|---:|
| Knee vs. ankle, all in frame | 27,348 / 243,291 | 606 / 5,442 |
| Knee vs. ankle, both gaps at least 100 mm | 1,401 / 157,013 | 35 / 3,480 |
| Knee vs. projected midpoint, both gaps at least 100 mm | 4 / 164,616 | 0 / 3,654 |
| Knee vs. projected midpoint, all three gaps at least 100 mm and both pairs spatially separated | 0 / 25,177 | 0 / 537 |

Each numerator counts reversed orderings. Each gap is measured between anatomical sides at one location. The separated pairs in the last row have different horizontal coordinates and at least 75.6 pixels of image distance at both the knees and the projected midpoints. This removes most views. Three camera observations of the same instant and adjacent frames are dependent. For the second row, leaving out each participant in turn gave pooled rates from 0.79% to 0.94%.

In 1,397 of the 1,401 clear endpoint reversals the projected midpoint gap fell below 100 mm. The four clear knee–midpoint reversals occurred in four clips of two participants. These counts limit the case for resampling a lower leg as a general error detector. They do not quantify occlusion, relative depth prediction error, the meaning of “forward” in an action, or foot geometry. No metric threshold was transferred to the decoder.
