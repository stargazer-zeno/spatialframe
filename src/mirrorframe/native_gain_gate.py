"""Learn direct/marked arbitration from paired training predictions on CPU.

Use rotations() on one question's native answer logits for each observed cyclic
order. fit() takes lists of those Views, optional marked Views (None on tool
failure), zero-based gold indices on the original option axis and source group
strings, all for training only. group_folds() yields (train, held) index arrays
for optional outer cross-fitting. predict_one() takes a direct View and a lazy
tool callback which returns a marked View or None. Its pred is on the original
option axis. Public option text is used only for the caller's raw tie-break.
"""

from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np


TIE_ATOL = 1e-12
SEED = 20260920
PRE_FEATURES = ("raw_margin", "raw_entropy", "raw_winner_votes", "raw_rotation_js")
POST_FEATURES = PRE_FEATURES + (
    "marked_margin", "marked_entropy", "marked_winner_votes", "marked_rotation_js",
    "raw_preference_for_raw_over_marked", "marked_preference_for_marked_over_raw",
)


@dataclass(frozen=True)
class View:
    probs: tuple
    winners: tuple
    features: tuple

    @property
    def pred(self):
        return self.winners[0] if len(self.winners) == 1 else -1


def _entropy(p):
    return -np.sum(p * np.log(np.maximum(p, np.finfo(float).tiny)), axis=-1)


def aligned_probabilities(probabilities):
    """Construct a View from one or all cyclic probability rows ALREADY on the original option axis."""
    rows = np.asarray(probabilities, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.ndim != 2 or rows.shape[1] not in (2, 4) or rows.shape[0] not in (1, rows.shape[1]):
        raise ValueError("Expected one row or all cyclic orders for a two/four-option question")
    if not np.isfinite(rows).all() or (rows < 0).any() or not np.allclose(rows.sum(1), 1, rtol=0, atol=1e-6):
        raise ValueError("Each probability row must be finite, nonnegative and sum to one")
    rows = rows / rows.sum(1, keepdims=True)
    pooled = rows.mean(axis=0)
    winners = tuple(int(i) for i in np.flatnonzero(pooled.max() - pooled <= TIE_ATOL))
    tied = rows.max(1, keepdims=True) - rows <= TIE_ATOL
    votes = tied / tied.sum(1, keepdims=True)
    sorted_p = np.sort(pooled)
    log_k = np.log(pooled.size)
    pooled_entropy = _entropy(pooled)
    features = (sorted_p[-1] - sorted_p[-2], pooled_entropy / log_k,
                votes[:, list(winners)].sum(1).mean(),
                max(0.0, float((pooled_entropy - _entropy(rows).mean()) / log_k)))
    return View(tuple(map(float, pooled)), winners, tuple(map(float, features)))


def rotations(logits, shifts=None):
    """Row with shift s encountered public options left-rotated by s; softmax first, then align."""
    rows = np.asarray(logits, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.ndim != 2 or rows.shape[1] not in (2, 4) or rows.shape[0] not in (1, rows.shape[1]):
        raise ValueError("Expected one or every cyclic logit row")
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite logit")
    shifts = list(range(len(rows))) if shifts is None else list(shifts)
    if len(shifts) != len(rows) or any(not isinstance(i, (int, np.integer)) for i in shifts):
        raise ValueError("Each logit row needs an integer left shift")
    if len(set(shifts)) != len(rows) or any(i < 0 or i >= rows.shape[1] for i in shifts):
        raise ValueError("Repeated or invalid rotation")
    p = np.exp(rows - rows.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return aligned_probabilities(np.stack([np.roll(row, shift) for row, shift in zip(p, shifts)]))


def public_raw_choice(view, option_texts):
    """Use the lexicographically smallest ORIGINAL public option text within a tie."""
    if len(option_texts) != len(view.probs) or not all(isinstance(t, str) for t in option_texts):
        raise ValueError("Provide public option text on the original axis")
    if view.pred >= 0:
        return view.pred
    best = min(option_texts[i] for i in view.winners)
    matches = [i for i in view.winners if option_texts[i] == best]
    if len(matches) != 1:
        raise ValueError("Identical tied option texts cannot define an order-independent unique option")
    return matches[0]


def group_folds(source_groups, seed=SEED):
    """Yield (train, held) arrays in input row order; deterministic five-fold partition by distinct source."""
    if any(not isinstance(g, str) or not g for g in source_groups):
        raise ValueError("Each row needs a nonempty source group string")
    groups = sorted(set(source_groups))
    if len(groups) < 2:
        return
    order = np.random.default_rng(seed).permutation(len(groups))
    k = min(5, len(groups))
    mapping = {groups[int(j)]: i % k for i, j in enumerate(order)}
    assignment = np.asarray([mapping[g] for g in source_groups])
    for j in range(k):
        yield np.flatnonzero(assignment != j), np.flatnonzero(assignment == j)


@dataclass(frozen=True)
class Rule:
    mean: tuple
    scale: tuple
    coef: tuple
    intercept: float

    def probability(self, features):
        x = (np.asarray(features, dtype=float) - self.mean) / self.scale
        logit = x @ self.coef + self.intercept
        return float(np.exp(-np.logaddexp(0.0, -logit)))


def _fit_rule(features, labels):
    """L2 logistic regression with C=1 (summed log loss), no class weights, unpenalized intercept."""
    if not labels or len(set(labels)) < 2:
        return None
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale <= 1e-12] = 1.0
    x = np.column_stack((np.ones(len(y)), (x - mean) / scale))
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    w = np.zeros(x.shape[1])
    w[0] = np.log(y.sum() / (len(y) - y.sum()))

    def objective(theta):
        z = x @ theta
        return np.logaddexp(0.0, (1.0 - 2.0 * y) * z).sum() + 0.5 * (theta[1:] @ theta[1:])

    for _ in range(100):
        z = x @ w
        p = np.exp(-np.logaddexp(0.0, -z))
        grad = x.T @ (p - y) + penalty @ w
        if np.max(np.abs(grad)) < 1e-8:
            break
        hessian = x.T @ ((p * (1.0 - p))[:, None] * x) + penalty
        step = np.linalg.solve(hessian, grad)
        score = objective(w)
        rate = 1.0
        while rate > 1e-8 and objective(w - rate * step) > score + 1e-11:
            rate *= 0.5
        if rate <= 1e-8:
            raise ArithmeticError("Logistic fit line search failed")
        w -= rate * step
    else:
        raise ArithmeticError("Logistic fit failed to converge")
    return Rule(tuple(map(float, mean)), tuple(map(float, scale)), tuple(map(float, w[1:])), float(w[0]))


def _disputed(d, m):
    return m is not None and d.pred >= 0 and m.pred >= 0 and d.pred != m.pred


def _post_features(d, m):
    return d.features + m.features + (
        d.probs[d.pred] - d.probs[m.pred], m.probs[m.pred] - m.probs[d.pred],
    )


def _post_training(direct, marked, labels, indices):
    features, targets = [], []
    for i in indices:
        d, m, gold = direct[i], marked[i], labels[i]
        if _disputed(d, m) and gold in (d.pred, m.pred):
            features.append(_post_features(d, m))
            targets.append(int(m.pred == gold))
    return _fit_rule(features, targets), targets


@dataclass(frozen=True)
class Policy:
    pre: Optional[Rule]
    post: Optional[Rule]
    counts: dict

    @staticmethod
    def _settings():
        return dict(schema="spatial_gain_policy_v1", pre_features=list(PRE_FEATURES),
                    post_features=list(POST_FEATURES), tie_atol=TIE_ATOL, threshold_gt=0.5,
                    seed=SEED, folds=5, logistic_c=1.0)

    def to_dict(self):
        return dict(self._settings(), **asdict(self))

    @classmethod
    def from_dict(cls, record):
        settings = cls._settings()
        if set(record) != set(settings) | {"pre", "post", "counts"} or any(record[k] != v for k,v in settings.items()):
            raise ValueError("Unexpected frozen policy schema or settings")
        def load_rule(key, size):
            rr = record[key]
            if rr is None:
                return None
            if not isinstance(rr, dict) or set(rr) != {"mean","scale","coef","intercept"}:
                raise ValueError("Invalid frozen rule shape")
            vectors = [np.asarray(rr[k], dtype=float) for k in ("mean","scale","coef")]
            if any(v.shape != (size,) or not np.isfinite(v).all() for v in vectors):
                raise ValueError("Invalid frozen feature dimensions or coefficient")
            intercept = rr["intercept"]
            if (vectors[1] <= 0).any() or not isinstance(intercept,(int,float)) or not np.isfinite(intercept):
                raise ValueError("Invalid frozen standardization or intercept")
            return Rule(*(tuple(map(float,v)) for v in vectors),float(intercept))
        if not isinstance(record["counts"], dict):
            raise ValueError("Missing fit counts")
        return cls(load_rule("pre",len(PRE_FEATURES)),load_rule("post",len(POST_FEATURES)),dict(record["counts"]))


def fit(direct, marked, labels, source_groups):
    """Fit on training rows only; the pre-call targets come exclusively from held-source post decisions."""
    n = len(direct)
    if not n or any(len(a) != n for a in (marked, labels, source_groups)):
        raise ValueError("Supply equally sized nonempty training arrays")
    for d, m, gold in zip(direct, marked, labels):
        if not isinstance(d, View) or not isinstance(gold, (int, np.integer)) or not 0 <= gold < len(d.probs):
            raise ValueError("Expected a direct View and original zero-based option index")
        if m is not None and (not isinstance(m, View) or len(m.probs) != len(d.probs)):
            raise ValueError("Mismatched marked and original options")
    features, targets = [], []
    held_sum = 0
    fold_counts = []
    for train, held in group_folds(source_groups):
        rule, y = _post_training(direct, marked, labels, train)
        fold = dict(training_decisive=len(y), training_fixed=sum(y), held=len(held), held_fixed=0, held_harmed=0)
        held_sum += len(held)
        for i in held:
            d, m, gold = direct[i], marked[i], labels[i]
            if rule is None or not _disputed(d, m) or rule.probability(_post_features(d, m)) <= 0.5:
                continue
            if gold in (d.pred, m.pred):
                features.append(d.features)
                useful = int(gold == m.pred)
                targets.append(useful)
                fold["held_fixed" if useful else "held_harmed"] += 1
        fold_counts.append(fold)
    post, y = _post_training(direct, marked, labels, range(n))
    counts = dict(rows=n, groups=len(set(source_groups)), held_predictions=held_sum, folds=fold_counts,
                  missing_marked=sum(m is None for m in marked), raw_ties=sum(d.pred < 0 for d in direct),
                  marked_ties=sum(m is not None and m.pred < 0 for m in marked),
                  post_fixed=sum(y), post_harmed=len(y)-sum(y),
                  pre_fixed=sum(targets), pre_harmed=len(targets)-sum(targets))
    return Policy(_fit_rule(features, targets), post, counts)


@dataclass(frozen=True)
class Decision:
    pred: int
    raw_choice: int
    request: bool
    available: bool
    accepted: bool
    pre_p: Optional[float]
    post_p: Optional[float]


def predict_one(policy: Policy, direct: View, fetch_marked: Callable[[], Optional[View]], raw_choice=None):
    """Deploy without labels. Never evaluate fetch_marked unless the pre-call policy requests it."""
    if raw_choice is None:
        raw_choice = direct.pred
    if not isinstance(raw_choice, (int, np.integer)) or raw_choice not in direct.winners:
        raise ValueError("For a raw tie pass the public text tie-break within the tied maxima")
    raw_choice = int(raw_choice)
    pre = policy.pre.probability(direct.features) if policy.pre is not None and direct.pred >= 0 else None
    if pre is None or pre <= 0.5 or policy.post is None:
        return Decision(raw_choice, raw_choice, False, False, False, pre, None)
    m = fetch_marked()
    if m is not None and (not isinstance(m, View) or len(m.probs) != len(direct.probs)):
        raise ValueError("Mismatched marked and original options")
    post = policy.post.probability(_post_features(direct, m)) if _disputed(direct, m) else None
    use = post is not None and post > 0.5
    return Decision(m.pred if use else raw_choice, raw_choice, True, m is not None, use, pre, post)
