"""Read signed learning of balanced, unstructured labels and uncertainty across crossed seeds."""

import numpy as np
from .sibling_stats import placements


def win(z):
    return 0.5 * (np.sign(z) + 1.0)


def groups(values, keep, ids):
    """Average within prompt and seed. A missing cell contributes no denominator."""
    values, keep = np.asarray(values, dtype=float), np.asarray(keep)
    assert values.shape == keep.shape and values.shape[1] == len(ids)
    assert keep.dtype == bool and np.isfinite(values).all()
    _, ix = np.unique(ids, return_inverse=True)
    n = int(ix.max()) + 1
    sum0 = np.zeros((n, len(values)), float)
    count = np.zeros_like(sum0)
    np.add.at(sum0, ix, (values * keep).T)
    np.add.at(count, ix, keep.T)
    support = count > 0
    good = support.any(axis=1)
    return (sum0 / np.maximum(1, count))[good], support[good]


def report(values, keep, ids, draws=0):
    n = np.asarray(keep).sum(1)
    if n.min() == 0:
        return dict(count=n.tolist())
    x, support = groups(values, keep, ids)
    base = x.sum(0) / support.sum(0)
    out = dict(
        rows=n.tolist(),
        prompts=support.sum(0).tolist(),
        per_seed=base.tolist(),
        mean=float(base.mean()),
    )
    if not draws:
        return out
    # Repeated column patterns have a multinomial count under a prompt bootstrap.
    # Include the observed denominator, since changed labels differ between seeds.
    s = x.shape[1]
    vectors, c = np.unique(np.column_stack((x, support)), axis=0, return_counts=True)
    rng = np.random.default_rng(154116)
    seed = rng.multinomial(s, np.ones(s) / s, size=draws)
    sample = []
    for i in range(0, draws, 256):
        w = rng.multinomial(len(x), c / len(x), size=min(draws - i, 256))
        scores = w @ vectors
        den = scores[:, s:]
        assert np.all(den > 0)
        sample.extend((seed[i : i + len(w)] * scores[:, :s] / den).sum(1) / s)
    out.update(draws=draws, ci95=np.quantile(sample, [0.025, 0.975]).tolist())
    return out


def gap(x, pair, length, per=False):
    a = x[pair].astype(float)
    if per:
        assert np.all(length[pair] > 0)
        a /= length[pair]
    assert np.isfinite(a).all()
    return a[:, 0] - a[:, 1]


def measures(mask, z, left, right, reference, pair, length, raw=False, per=False):
    """Left is policy A (or last saw A), right B."""
    assert all(z[k].shape == mask.shape for k in "ABC")
    a, b, c = (z[k] for k in "ABC")
    old = 0.0 if raw else gap(reference, pair, length, per)
    # Direct likelihood contrast cancels the reference even if the terms are large.
    u = gap(left, pair, length, per)
    v = gap(right, pair, length, per)
    m, n = u - old, v - old
    direction = a * (u - v)
    x, y = win(m * a), win(n * b)
    len_sign = np.sign(length[pair[:, 0]] - length[pair[:, 1]])
    return dict(
        direction=win(direction),
        signed=direction,
        magnitude=abs(direction),
        first=x,
        second=y,
        average=(x + y) / 2,
        both=x * y,
        disagreement=win(-m * n),
        unused=win((u - v) * c),
        unused_single=(win(m * c) + win(n * c)) / 2,
        other_assigned=(win(m * b) + win(n * a)) / 2,
        prior=(win(a) + win(b)) / 2,
        longer=(win(a * len_sign) + win(b * len_sign)) / 2,
        either_zero=((m == 0) | (n == 0)).astype(float),
    )


def visits(steps, n):
    out = np.zeros(n, int)
    count = np.zeros(n, int)
    for j, block in enumerate(steps):
        ids = sum(block, [])
        out[ids] = j + 1
        np.add.at(count, ids, 1)
    assert count.min() > 0
    return out, count


def masks(mask, z, clip, steps):
    time, count = visits(steps, len(mask))
    changed = z["A"] != z["B"]
    assert np.all(~changed | mask)
    use = dict(
        all=mask,
        changed=changed,
        stable=mask & ~changed,
        background=~mask,
        complete=changed & ~clip,
        clipped=changed & clip,
    )
    for k in (1, 2, 3):
        use["visits" + str(k)] = changed & (count == k)
    for k in range(4):
        use[f"quarter{k+1}"] = changed & (time > 128 * k) & (time <= 128 * (k + 1))
    return use


def training(mask, clip, pairs, length, g, ref, seeds, draws):
    subgroup = {}
    results = {}
    auc = {}
    for p, s, t in seeds:
        z = p["signs"]
        subs = masks(mask, z, clip, p["steps"])
        for k, sel in subs.items():
            subgroup.setdefault(k, []).append(sel)
        for key, raw, per in (
            ("total", False, False),
            ("native", True, False),
            ("token", False, True),
        ):
            rc = measures(mask, z, s, t, ref, pairs, length, raw, per)
            tab = results.setdefault(key, {})
            for k, v in rc.items():
                tab.setdefault(k, []).append(v)
            x = rc["magnitude"]
            val = placements(x[subs["changed"]], x[subs["stable"]])
            auc.setdefault(key, []).append(float(val.mean()))
    out = {}
    for key, vals in results.items():
        line = {}
        for tag, h in subgroup.items():
            if not np.any(h):
                continue
            main = tag in ("all", "changed", "stable")
            if not main and key != "total":
                continue
            small = (
                ("direction", "signed", "average", "disagreement")
                if tag != "background"
                else ("average", "disagreement", "magnitude")
            )
            panel = {}
            for name in vals if main else small:
                if key == "native" and name in (
                    "magnitude",
                    "direction",
                    "unused",
                    "signed",
                ):
                    continue
                bootstrap = key == "total" and (
                    (
                        tag == "changed"
                        and name in ("direction", "both", "unused", "disagreement")
                    )
                    or (
                        tag == "all"
                        and name in ("average", "other_assigned", "unused_single")
                    )
                    or (tag == "complete" and name == "direction")
                )
                panel[name] = report(vals[name], h, g, draws if bootstrap else 0)
            line[tag] = panel
        if key != "native":
            line["detection"] = dict(per_seed=auc[key], mean=float(np.mean(auc[key])))
        out[key] = line
    return out, results["total"], subgroup["changed"]


def heldout(pairs, length, g, ref, seeds, draws):
    out = {}
    for name, per in (("total", False), ("token", True)):
        vals = {}
        for _, s, t in seeds:
            base = gap(ref, pairs, length, per)
            a, b = [gap(w, pairs, length, per) - base for w in (s, t)]
            for tag, v in dict(
                first=win(a),
                second=win(b),
                mean=(win(a) + win(b)) / 2,
                difference=win(a) - win(b),
                decision_change=win(-a * b),
                gap_change=abs(a - b),
                length=win(length[pairs[:, 0]] - length[pairs[:, 1]]),
            ).items():
                vals.setdefault(tag, []).append(v)
        out[name] = {
            k: report(
                v,
                np.ones_like(v, bool),
                g,
                draws
                if name == "total" and k in ("mean", "difference", "decision_change")
                else 0,
            )
            for k, v in vals.items()
        }
    return out


def progress(current, old, mask, g, draws):
    out = {}
    for k in [
        "direction",
        "signed",
        "magnitude",
        "first",
        "second",
        "both",
        "disagreement",
    ]:
        u = np.array(current[k])
        v = np.array(old[k])
        out[k] = report(
            u - v, mask, g, draws if k in ("direction", "both", "disagreement") else 0
        )
    return out
