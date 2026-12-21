"""Four rounds to estimate directional regressions on a fixed 50k panel.

A callback receives a one-dimensional NumPy integer array of selected row
indices, and returns binary errors in that order. True means incorrect.
A current grade costs one unit. Use either two predecessors costing one
each, or one predecessor costing two. No responses are supplied for free.

    result = audit(current_errors, [previous_errors, older_errors],
                   np.random.default_rng(1729))
    print(result.fractions, result.cost)

For batched or asynchronous evaluation use requests(). Nothing about model
loading, training, or benchmark infrastructure is required by this code.
The design is restricted to exactly 50,000 rows and total old price two.
"""
from dataclasses import dataclass
import numpy as np

N = 50_000
P = N // 16
R = N - P
W = 2


@dataclass(frozen=True)
class Request:
    phase: str
    current: np.ndarray
    previous: np.ndarray


@dataclass(frozen=True)
class Estimate:
    fractions: np.ndarray
    total_errors: float
    successes: np.ndarray
    rounds: int
    H: int
    L: int
    c: int
    h: int
    C: int
    j: int

    @property
    def cost(self):
        return N - self.h + W * self.j


def length(H):
    """Size of the suffix before choosing a reserve."""
    H = int(H)
    if not 0 <= H <= P:
        raise ValueError('Invalid pilot count')
    denom = P + 2 * (H + 8)
    for L in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        if L * denom >= 2 * N * (H + 8):
            return L
    return 35000


def reserve(L, c):
    """Budget reserved before the last current-model wave."""
    L, c = int(L), int(c)
    if not W < L < R or not 0 <= c <= N - L:
        raise ValueError('Invalid prefix')
    return W * min((L - 1) // W, 1 + N * c // (N - L + W * c))


def total(H, L, c, h, C):
    """Debiased current error count. Return a ratio of Python integers."""
    b = c - H
    a = C - c
    s = L - h
    prior = reserve(L, c-1) if b else h
    k = R - h
    k0 = R - prior
    top = (H * k + (b + a) * R) * s * k0 - b * (s - a) * R * (h - prior)
    bottom = k * k0 * s
    return top, bottom


def binary(values, shape):
    a = np.asarray(values)
    if a.shape != shape or not np.all((a == 0) | (a == 1)):
        raise ValueError('Expected one binary error per requested grade')
    return a.astype(bool)


def requests(rng, k=2):
    """Send the current grades for each of the first three waves as a vector.

    The fourth request, if present, asks for all k prior checkpoints on
    the same indices. Send a (k, j) matrix. The final value is an Estimate.
    """
    if k not in (1, 2):
        raise ValueError('Use one or two predecessors with combined price two')
    order = rng.permutation(N)
    empty = np.empty(0, np.int64)
    y1 = yield Request('pilot', order[:P].copy(), empty)
    y1 = binary(y1, (P,))
    H = int(y1.sum())
    L = length(H)
    y2 = yield Request('extend', order[P:N-L].copy(), empty)
    y2 = binary(y2, (R-L,))
    c = H + int(y2.sum())
    h = reserve(L, c)
    y3 = yield Request('screen', order[N-L:N-h].copy(), empty)
    y3 = binary(y3, (L-h,))
    seen = order[:N-h][np.concatenate((y1, y2, y3))]
    C = len(seen)
    j = min(C, h // W)
    num, den = total(H, L, c, h, C)
    if j:
        check = seen if j == C else rng.choice(seen, size=j, replace=False)
        older = yield Request('verify', empty, check)
        successes = (~binary(older, (k, j))).sum(axis=1)
        rates = np.array([(int(x) * num) / (N * j * den) for x in successes])
    else:
        successes = np.zeros(k, np.int64)
        rates = np.zeros(k)
    return Estimate(rates, num/den, successes, 3 + int(j > 0), H, L, c, h, C, j)


def audit(ask_current, predecessors, rng):
    """Callbacks can load and release each checkpoint once per audit."""
    old = tuple(predecessors)
    gen = requests(rng, len(old))
    request = next(gen)
    while True:
        if len(request.current):
            response = ask_current(request.current.copy())
        else:
            response = [f(request.previous.copy()) for f in old]
        try:
            request = gen.send(response)
        except StopIteration as end:
            return end.value
