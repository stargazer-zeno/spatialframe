# Reflection agreement and local depth accuracy

This draft describes a [single-clip measurement pilot](../../reports/mq186_video/README.md). Its purpose is to separate repeatable image measurements from correct depth order before attempting a larger transfer analysis.

We used four preselected time points from the first training clip of ASPset-510. For each of the two outer cameras, we estimated depth on the native image and on its horizontal reflection. We restored the reflected depth map to the original coordinates. The estimator received RGB alone. Projected reference joints localized the sampling windows, so this diagnostic excludes person detection and joint localization errors.

Of 16 ankle-to-knee comparisons, 15 retained the same nonzero sign after reflection. Nine of those 15 agreed with the reference skeleton. The sole comparison discarded by the consistency check had the correct sign in the original image. Both legs gave stable signs in seven views, including two views where both signs were wrong. The ankle windows on opposite legs overlapped in all eight views, as did the knee windows. These observations motivate measuring joint error rates and the effect of overlapping image support in a larger sample.

We applied only the fold that excluded this participant. Both the clean and the noise-aware corrections preserved every camera decision of the 2D predictor. The predictor recovered camera order in seven of eight views and in both views at three of four time points. None of the four time points met the prespecified margin requirements. This pilot provides no estimate of the effect on strong camera-order reversals.
