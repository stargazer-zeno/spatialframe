# Does candidate verification transfer to hand–object reasoning?

We tested a component of the [pose-assisted pipeline](README.md) on 242 previously used HICO training images spanning 25 object nouns. Each request specified a person rectangle and an object noun. A single-sided HAKE holding label served as a proxy. We kept the pose and anatomical mapping fixed and changed the readout on the 128 images with two wrist candidates. The remaining 114 predictions were shared. The original MirrorQA evaluation was unchanged.

For each palette, the selection prompt asks for the ring color of the hand holding the object. Verification instead scores whether the red-ringed hand answers the same question. Exchanging colors gives one score per wrist. We subtract the two yes-versus-no margins before applying the pose mapping. An alternative prompt assigns neutral names to the two candidates. All three strategies use 354 image–text inputs per model across this panel. The [protocol](../../reports/mq178_hands/protocol.md) specifies the primary contrast and additional controls.

| Model | Color selection | Red verification | Neutral names | Geometry first | Verification minus selection, pp (95% interval) | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 195 | 196 | 195 | 190 | +0.41 [−1.96, 2.89] | 1.000 |
| Qwen3-VL-8B-Instruct | 178 | 190 | 189 | 185 | +4.96 [0.00, 9.50] | 0.161 |

Entries count side matches out of 242. Intervals resample noun groups. Exact two-sided sign flips of group totals were adjusted across the two models using Holm's procedure. Compared with neutral names, verification corrected ten answers and broke nine on 4B. The corresponding counts on 8B were six and five.

In the [supplementary breakdown](../../reports/mq178_hands/conflict.md) on 8B, verification gained eleven net matches on 29 images where selection and geometry disagreed. Changing a binary decision in that subset necessarily favors geometry. On 91 agreements, verification recovered one of fourteen shared misses and introduced three errors. Eight images lacked a geometric decision and contributed three net matches. Requiring a matching object box at IoU ≥ 0.5 yielded 148 joint matches for verification and 151 for geometry first, which used 114 image–text inputs. All methods shared the same proposed boxes. These counts exclude perception costs.

The results provide limited evidence for an improvement specific to verification. The proxy cannot identify physical contact, and the observed gains could depend on the response format. The [full report](../../reports/mq178_hands/README.md) provides selection effects, color controls, cost and robustness checks. We retain the existing pipeline.
