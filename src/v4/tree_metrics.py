"""Compare constrained greedy choices and marginalized program probabilities."""

import numpy as np


def hard(p):
    return (np.sign(p - 0.5) + 1) / 2


def choice(x, y):
    # Conditional probability of the first of two alternatives.
    return np.where(x == y, 0.5, np.exp(x - np.logaddexp(x, y)))


def front(x):
    assert x.ndim == 3 and x.shape[1:] == (2, 2)
    return np.stack([x[:, 0, 0], x[:, 1, 1]], axis=1)


def evaluate(h, a, b, w):
    """h=P(Answer), a and b are front-body probabilities. w uses full paths."""
    g = hard(h)
    return dict(
        SS=h * a + (1 - h) * b,
        HS=g * a + (1 - g) * b,
        SH=h * hard(a) + (1 - h) * hard(b),
        HH=g * hard(a) + (1 - g) * hard(b),
        W=w,
        A=a,
        B=b,
        H=h,
    )


def stages(credit):
    ss, sh, hs, hh = [credit[q] for q in ("SS", "SH", "HS", "HH")]
    h = ((hs - ss) + (hh - sh)) / 2
    b = ((sh - ss) + (hh - hs)) / 2
    assert np.allclose(ss + h + b, hh, atol=1.0e-12, rtol=0)
    return h, b


def compute(raw, identical=None):
    assert raw.ndim == 5 and raw.shape[1:] == (2, 2, 2, 9)
    if identical is None:
        identical = np.zeros(len(raw), bool)
    assert len(identical) == len(raw)
    # Every branch has one canonical shared prefix. Score both children
    # against the exact same hidden state (the first leaf in storage order).
    first = raw[:, :, 0, 0, 3:5]
    fork = raw[:, :, :, 0, 6:8]
    h = choice(first[..., 0], first[..., 1])
    # Construct within each heading instead of mixing two conditional prefixes.
    a = choice(front(fork[:, :, 0]), front(fork[:, :, 0, ::-1]))
    b = choice(front(fork[:, :, 1]), front(fork[:, :, 1, ::-1]))
    a[identical] = b[identical] = 0.5
    full = first[..., None] + raw[:, :, :, 0, 1, None] + fork + raw[..., 2]
    per_body = np.logaddexp.reduce(full, axis=2)
    per_head = np.logaddexp.reduce(full, axis=3)
    # If the supplied programs coincide there are two different replies, not four.
    per_body[identical] -= np.log(2.0)
    per_head[identical] -= np.log(2.0)
    logmass = np.logaddexp.reduce(per_body, axis=2)
    assert np.allclose(
        logmass, np.logaddexp.reduce(per_head, axis=2), atol=1.0e-8, rtol=0
    )
    assert logmass.max() < 0.001
    w = choice(front(per_body), front(per_body[:, :, ::-1]))
    w[identical] = 0.5
    local = evaluate(h, a, b, w)
    local.update(chooseSS=hard(local["SS"]), chooseW=hard(w))
    assert all((v >= 0).all() and (v <= 1.0000001).all() for v in local.values())
    support = dict(
        heading=np.exp(first).sum(-1),
        answer=np.exp(fork[:, :, 0]).sum(-1),
        solution=np.exp(fork[:, :, 1]).sum(-1),
        full=np.exp(logmass),
        outside_heading=first.max(-1) < raw[:, :, 0, 0, 5],
        outside_answer=fork[:, :, 0].max(-1) < raw[:, :, 0, 0, 8],
        outside_solution=fork[:, :, 1].max(-1) < raw[:, :, 1, 0, 8],
        tied_heading=first[..., 0] == first[..., 1],
        tied_answer=fork[:, :, 0, 0] == fork[:, :, 0, 1],
        tied_solution=fork[:, :, 1, 0] == fork[:, :, 1, 1],
        abs_gap=abs(w - local["SS"]),
    )
    for key in ("answer", "solution"):
        support[key][identical] /= 2.0
    assert all(np.isfinite(a).all() and a.max() <= 1.001 for a in support.values())
    align = dict(
        discrepancy_max=float(np.abs(full - raw[..., 0]).max()),
        discrepancy_mean=float(np.abs(full - raw[..., 0]).mean()),
    )
    return local, support, align


def small(p):
    return dict(
        mean=float(p.mean()),
        p10=float(np.quantile(p, 0.1)),
        median=float(np.median(p)),
        p90=float(np.quantile(p, 0.9)),
        n=int(p.size),
    )


def predicted(ideal, arm):
    if arm.startswith("P"):
        out = int(arm[1:-1])
        h = out / 16
        p = 6 / out
        q = 6 / 16
        b = 0
    elif arm.startswith("Away"):
        h, p, q, b = 5 / 8, 0.5, 0.5, 0.5
    else:
        assert arm.startswith(("Whole", "At"))
        h, p, q, b = 5 / 8, 4 / 5, 0.5, 0
    return (
        dict(H=h, A=p, B=b, SS=q, W=q)
        if ideal
        else dict(H=h, A=1 - p, B=1 - b, SS=1 - q, W=1 - q)
    )


def describe(raw, arm, identical=None):
    p, s, z = compute(raw, identical)
    target = predicted(arm.endswith("F"), arm)
    return p, dict(
        rows=len(raw),
        support={k: small(v.astype(float)) for k, v in s.items()},
        probabilities={k: small(v) for k, v in p.items()},
        training_target=target,
        discrepancy_from_tie_targets={
            k: small(abs(p[k] - v)) for k, v in target.items()
        },
        prefix_check=z,
    )


def difference(x):
    assert x.shape[-1] == 2
    return x[..., 0] + x[..., 1] - 1


def by_grade(prob, a):
    assert a.shape == (prob.shape[-2],) and a.dtype.kind == "b"
    first = np.where(a, prob[..., 0], prob[..., 1])
    last = 1 - np.where(a, prob[..., 1], prob[..., 0])
    assert np.allclose(first - last, difference(prob), atol=1e-12, rtol=0)
    return dict(first=first, last=last, mean=(first + last) / 2)


def contrasts(pair):
    left, right = pair
    assert left.keys() == right.keys()
    out = {k: (difference(left[k]) - difference(right[k])) / 2 for k in left}
    out["heading"], out["body"] = stages(out)
    return out
