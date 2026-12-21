# S2 development comparisons

Record of scope before the new visual observations. Use the existing exposed
3DSR 915-question analysis set for hypothesis selection and the marked AV2 dev
set for fresh local verification. Do not use reserved data. Report negative
outcomes, compare repairs and harms per source and count missing answers as
incorrect. No RL until a second check adds independent value. Fixed AV2 actions
are viewer and target re-detection (including fresh viewer heading), and mirrored
heading on the original viewer crop. Each individual policy may inspect at
most two extra observations. Compare against doing nothing, unconditional
relocalization and simple missing-box checks. Count DINO and OA separately.
Evaluate information gain against raw geometric margin, ranked hypotheses
and votes. Report cache replay separately from measured inference time.

For 3DSR use public text-only parsing, frozen geometry, a fresh joint two-phrase
Grounding DINO forward at 320/448, and a new mirrored observer crop through
Orient Anything. Apply these as evidence over the original support, without
substituting coordinates or reusing stale canvas decisions. Compare to unmodified
archived Direct, Dual and Probe-Allo as separate historical baselines, not as
new end-to-end responses. Collect observations before scoring. Only the primary
candidate's orientation is rechecked, not all alternatives.

Before scoring new predictions: for 3DSR the primary scheduling contrast is
answer-information gain vs increasing raw-margin order at 180 joint detector
and 180 mirror requests. Calls may overlap on a question, never above two.
Include fixed random seeds, one-action ablations and all-action results. Each
full signed posterior keeps up to four entity pairs with two antipodal states
each. Include eight-pair unsigned vote as a separate baseline. For AV2 compare
relocalization, mirrored verification and adaptive selection to the unchanged
S1 ray-height solver. Match new action counts and report actual detector and
orientation counts. Pilot results are exploratory and were previously exposed.
