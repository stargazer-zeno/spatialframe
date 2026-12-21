# S1 AV2 pilot scope

Use for development diagnostics only. Input is one full marked RGB photograph,
one question and two options. No reserved predictions, no direct benchmark
comparison. Geometric signs follow the existing OA convention. No private
calibration, track, score or question metadata for the predictor.

Before opening any dev answers, freeze screen, heading, height, ground and
ray_height outputs. Primary comparison for planning is ray_height vs heading
on the success of BOTH base and reference-frame-swap questions. Report every
variant. Use discordant image pairs for the paired 5 percentage point estimate
at two-sided alpha 0.05 and power 0.80. Abstentions count as errors. Track
flip correctness and paired success separately, also stratify by max candidate
vehicle overlap >=10%. Separate privileged diagnostics using the annotated
camera-space heading and displacement to localize errors; no oracle is a method.
One observed log supplies one image. Geography and pre-training independence
remain uncertain. Human review is required separately.
