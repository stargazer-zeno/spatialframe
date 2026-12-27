"""Finite, noiseless reference queries under the pinned MQ98 information sets.

Used by mq98_policy and the semantic checks. No label or realized reference
is accepted by plan(). The returned decision tree can be executed one bit at
a time with run(). Integer weights and prices in twentieths avoid tie drift.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import gcd, lcm


@dataclass(frozen=True)
class Belief:
    task: str
    counts: tuple
    weights: tuple

    @property
    def answers(self):
        if self.task == "exist":
            return tuple(int(x > 0) for x in self.counts)
        return self.counts


@dataclass(frozen=True)
class Tree:
    # For an identity action, index is the position in the allowed anchor
    # sequence. For a comparison it is a one-based rank in the matched pool.
    value: int
    guess: int
    action: tuple | None = None
    yes: object = None
    no: object = None


def belief(task, counts, empirical=None):
    if task not in ("count", "exist") or not counts or tuple(sorted(counts)) != tuple(counts):
        raise ValueError("task or ordinal counts")
    if not empirical:
        return Belief(task, tuple(counts), (1,)*len(counts))
    ys = tuple(int(x > 0) for x in counts) if task == "exist" else counts
    sizes = Counter(ys)
    multiple = lcm(*sizes.values())
    values = [(1+empirical.get(y, 0))*multiple//sizes[y] for y in ys]
    divisor = gcd(*values)
    return Belief(task, tuple(counts), tuple(v//divisor for v in values))


def majority(mass):
    return min(mass, key=lambda y: (-mass[y], y))


def split_options(counts, ids, interface):
    if interface == "id":
        for i in ids:
            yield ("id", i), (i,), tuple(j for j in ids if j != i)
    elif interface == "side":
        for pos in range(1, len(ids)):
            lower = counts[ids[pos-1]]
            if lower < counts[ids[pos]]:
                yield ("side", lower+1), ids[pos:], ids[:pos]
    else:
        raise ValueError("unknown interface")


@lru_cache(maxsize=8192)
def plan(b, interface, cap, cost, mode):
    """Exact planning or fixed policies on the same legal questions.

    Value is 20 times the unnormalized expected utility. A greedy policy
    compares one-step utility only when choosing each action. It can ask
    again after seeing that action's response, up to the same cap.
    """
    if mode not in ("optimal", "greedy", "balanced", "edge", "greedy_balanced"):
        raise ValueError("mode")
    if interface not in ("id", "side") or cost < 0 or cap < 0:
        raise ValueError("interface or budget")
    w, ys = b.weights, b.answers

    def leaf(ids):
        mass = Counter()
        for j in ids:
            mass[ys[j]] += w[j]
        g = majority(mass)
        return Tree(20*mass[g], g)

    def step(ids, remaining):
        fallback = leaf(ids)
        total = sum(w[j] for j in ids)
        if remaining == 0 or fallback.value == 20*total:
            return fallback
        tax = cost*total
        if mode == "optimal":
            best = fallback
            for a, u, v in split_options(b.counts, ids, interface):
                x = step(u, remaining-1)
                y = step(v, remaining-1)
                value = x.value+y.value-tax
                if value > best.value:
                    best = Tree(value, fallback.guess, a, x, y)
            return best
        chosen = None
        score = None
        for a, u, v in split_options(b.counts, ids, interface):
            balance = -abs(2*sum(w[i] for i in u)-total)
            if mode.startswith("greedy"):
                gain = leaf(u).value+leaf(v).value-tax-fallback.value
                if gain <= 0:
                    continue
                key = (gain, balance if mode == "greedy_balanced" else 0)
            elif mode == "balanced":
                key = (balance,)
            else:
                key = (0,)
            if score is None or key > score:
                score, chosen = key, (a, u, v)
        if chosen is None:
            return fallback
        a, u, v = chosen
        x, y = step(u, remaining-1), step(v, remaining-1)
        return Tree(x.value+y.value-tax, fallback.guess, a, x, y)

    return step(tuple(range(len(w))), cap)


def run(tree, observe):
    """Only the one requested binary response reaches the decision rule."""
    calls = 0
    while tree.action is not None:
        bit = observe(*tree.action)
        if type(bit) is not bool:
            raise ValueError("expected one bit")
        tree = tree.yes if bit else tree.no
        calls += 1
    return tree.guess, calls


def replay(tree, b, actual_position):
    def observe(interface, index):
        if interface == "id":
            return index == actual_position
        return b.counts[actual_position] >= index
    return run(tree, observe)
