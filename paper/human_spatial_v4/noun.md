# Does the verification prompt rely more on the named object?

An increase in hand-side matches can result from changing how the model responds. To probe whether the change also alters the use of local visual evidence, we crossed the response format with the object noun and the location of an occlusion. We used all 76 previously matched examples across 20 nouns on the [HICO development panel](../../reports/mq178_hands/README.md). This restriction retains 76 of 120 examples with a geometric prediction and 76 of the 242 images overall. Each question specifies the person in a gray box.

The original question names an object (Q). A second version substitutes “object” (G). We mask the estimated object foreground outside protected hand regions (T) or translate the same mask to a matched control location (C). Wrist markers, the person box and the mapping to anatomical side stay fixed. Both direct selection (L) and red-ring verification (R) use the two color permutations. For each method, we count matches to the original HAKE holding-side proxy. Under each wording, a positive C minus T count means the target mask caused a net loss of matches. We subtract the generic difference from the named difference and compare this quantity between R and L.

| Model | L named / generic | R named / generic | Additional effect of R in percentage points (95% interval) | Adjusted p |
|---|---:|---:|---:|---:|
| Qwen3.5-4B | −1 / −1 | +2 / −4 | +7.89 [1.14, 17.86] | 0.219 |
| Qwen3-VL-8B-Instruct | −2 / −3 | +1 / +1 | −1.32 [−10.00, 7.69] | 1.000 |

Intervals resample noun groups. Exact sign flips of the group totals are adjusted across the two primary comparisons using Holm's procedure. Only seven groups on 4B and eight on 8B had nonzero contrasts. On 4B, the positive contrast partly reflects a gain under the target mask when the question is generic. On 8B, verification changed 18 decisions when we removed the noun from the original prompt, compared with nine for selection. Yet verification lost one net match under the target mask with either wording.

The data do not establish a consistent increase in reliance on the named region. The generic prompt can be ambiguous, and automated masks can miss the intended object or obscure contextual cues. Altered inputs have no new ground truth. These are sensitivity measurements on previously used training images. The [complete analysis](../../reports/mq179_noun/README.md) includes masking controls, costs and subgroup sensitivity.
