"""Measure wins broken by a solver's transition from wrong to right."""

import argparse
from collections import defaultdict
import numpy as np
from tiebench import save_json
from . import REPORT
from .competition import FIXED, TEST
from .four_transfer import SOURCE
from .report_competition import argmax, as_stats
from .report_reliability import get_inputs, loaded


def path_metrics(before, after, passing_before, passing_after, slot, prob_before, prob_after):
    """All arrays retain rotation, item, then identity. The designated identity is zero."""
    q, n, k = prob_before.shape
    assert prob_before.shape == prob_after.shape and passing_before.shape == passing_after.shape == (
        n,
        k,
    )
    assert before.shape == after.shape == (q, n)
    assert np.array_equal(passing_before[:, 1:], passing_after[:, 1:])
    assert ((before >= 0) & (after >= 0) & (before < k) & (after < k)).all()
    ix = np.arange(n)
    orders = np.arange(q)[:, None]
    old = passing_before[ix, before]
    new = passing_after[ix, after]
    x, z = passing_before[:, 0], passing_after[:, 0]
    regress = old > new
    recover = old < new
    good = (x == 0) & (z == 1)
    bad = (x == 1) & (z == 0)
    hard = good & passing_before[:, 1:].any(1) & (~passing_before[:, 1:].astype(bool)).any(1)
    fail = regress & good
    assert np.all(((before != 0) & (after != 0) & (before != after))[fail])
    mo = prob_before[orders, ix, before] - prob_before[orders, ix, after]
    mn = prob_after[orders, ix, after] - prob_after[orders, ix, before]
    strict = (mo > 2e-6) & (mn > 2e-6)
    selected = lambda a: np.broadcast_to(a, (q, n))[slot].reshape(-1, n).mean(0)
    out = {}
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        cell = (x == a) & (z == b)
        for name, v in dict(
            count=cell, old=old, new=new, loss=regress, win=recover, net=new.astype(float) - old
        ).items():
            out[f"{a}{b}_{name}"] = selected(v * cell)
    out.update(
        strict_loss=selected(strict & fail),
        at_risk=selected(hard & old.astype(bool)),
        upgrade=selected(good),
        downgrade=selected(bad),
        replace_selected=selected((after == 0) & good),
        old_selected=selected((before == 0) & good),
        net=selected(new.astype(float) - old),
    )
    assert np.allclose(sum(out[c + "_net"] for c in ("00", "01", "10", "11")), out["net"])
    assert (out["01_loss"] <= out["at_risk"]).all()
    return out


def data(before, after, mask):
    assert before.names[1:] == after.names[1:]

    def choose(s):
        visible = s.feasible.astype(bool)
        permitted = visible | ~visible.any(1, keepdims=True)
        return argmax(np.where(permitted, s.scores, -np.inf) if mask else s.scores, s.names)

    p, q = choose(before), choose(after)
    return p, q, before.passed, after.passed, before.scores, after.scores


def resample(series, groups, draws=4000):
    """Cluster resampling of paired numerator and denominator, retaining zero-event draws."""
    u, ix = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(141122)
    nseed = len(next(iter(series.values())))
    sw = rng.multinomial(nseed, np.ones(nseed) / nseed, size=draws) / nseed
    weights = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=draws)
    ones = np.eye(len(u))[ix]
    out = {}
    for k in ("01_loss", "01_net", "01_win", "strict_loss"):
        for b in ("01_count", "01_old", "at_risk") if k == "01_loss" else ("01_count",):
            if not series[b].sum():
                out[k + "_per_" + b] = None
                continue
            den = (weights @ (series[b] @ ones).T * sw).sum(1)
            num = (weights @ (series[k] @ ones).T * sw).sum(1)
            samples = 100 * num[den > 0] / den[den > 0]
            out[k + "_per_" + b] = dict(
                point=100 * float(series[k].sum() / series[b].sum()),
                ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
                nonempty=int(len(samples)),
            )
    return out


def report(name, reader, arms, seeds):
    task, src, p, _, meta = get_inputs(name, no_vote=True)
    refs = {}
    metrics = {}
    series = defaultdict(list)
    for a in arms:
        for s in seeds:
            seed = 140601 if a in ("base", "verify_base") else s
            _, slates, details = loaded(name, task, src, p, reader, a, seed)
            refs[a + "_" + str(seed)] = details
            initial = slates["gr8"]
            assert initial.names[1:] == FIXED
            for m in TEST[task][1:]:
                current = slates[m]
                if a.startswith("verify"):
                    assert np.array_equal(initial.scores[:, :, 1:], current.scores[:, :, 1:])
                for mask in (False, True):
                    before, after, x, z, po, pn = data(initial, current, mask)
                    for i in [0, 1, 2, 3, slice(None)]:
                        pos = "mean" if isinstance(i, slice) else str(i)
                        vals = path_metrics(before, after, x, z, i, po, pn)
                        if a.startswith("verify"):
                            assert not vals["01_loss"].any()
                        for k, v in vals.items():
                            series[a, m, mask, pos, k].append(v)
    series = {k: np.array(v) for k, v in series.items()}
    # Every slot and rotation uses the same set of upgrades.
    for arm in arms:
        metrics[arm] = {}
        for m in TEST[task][1:]:
            metrics[arm][m] = {}
            for mask in [True, False]:
                group = {}
                for pos in ("mean", "0", "1", "2", "3"):
                    by_key = {key[-1]: v for key, v in series.items() if key[:4] == (arm, m, mask, pos)}
                    group[pos] = dict(
                        counts_per_seed={k: v.sum(1).tolist() for k, v in by_key.items()},
                        distinct_affected=int((by_key["01_loss"] > 0).any(0).sum()),
                        conditional=resample(by_key, p.cluster),
                    )
                    if pos == "mean":
                        group[pos]["whole_workload"] = as_stats(
                            {
                                k: by_key[k]
                                for k in ("01_loss", "01_win", "01_net", "strict_loss", "net")
                            },
                            p.cluster,
                        )
                        print(
                            arm,
                            m,
                            mask,
                            *(
                                float(by_key[k].sum())
                                for k in ("01_count", "01_old", "01_win", "01_loss", "strict_loss")
                            ),
                        )
                metrics[arm][m]["masked" if mask else "free"] = group
    return dict(
        arm_names=arms,
        seed_ids=seeds,
        name=name,
        reader=reader,
        inputs=meta,
        details=refs,
        stats=metrics,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name", choices=(*TEST, *SOURCE))
    a.add_argument("reader")
    a.add_argument("--arms", default="set,verify")
    a.add_argument("--seeds", default="140601")
    args = a.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    arms = args.arms.split(",")
    result = report(args.name, args.reader, arms, seeds)
    label = f"{args.name}_{args.reader}_{'-'.join(arms)}_{len(seeds)}s.json"
    save_json(REPORT / "monotone" / label, result, overwrite=True)
