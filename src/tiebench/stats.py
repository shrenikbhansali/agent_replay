"""Unified v3 statistical inference library (E0.3 / Plan A §12 / Plan C W0.7).

Implements:
- Paired 10,000-draw cluster x seed bootstrap with percentile 95% CIs
- Leave-one-cluster-out (LOCO) and leave-one-seed-out (LOSO) influence diagnostics
- Two One-Sided Tests (TOST) equivalence testing
- Step-down Holm-Bonferroni multiplicity control
- Exact binary deployment metrics (A, F, R, W) with R = A - W/2 invariant
- Four-cell C2 conditional interaction I and global equivalence check
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def bootstrap_ci(
    samples: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    lo = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def tost_from_bootstrap(
    point: float,
    boot_samples: np.ndarray,
    margin: float,
    alpha: float = 0.05,
) -> Dict[str, float | bool]:
    """Bootstrap TOST equivalence test against [-margin, +margin].

    Passes at level alpha iff the (1 - 2*alpha) CI lies strictly inside (-margin, +margin),
    equivalently max(p_lower, p_upper) < alpha.
    """
    assert margin > 0.0
    # One-sided bootstrap p-values for H0_low: theta <= -margin, H0_high: theta >= +margin
    # Shift bootstrap distribution around null boundaries using percentile inversion:
    lo_90 = float(np.percentile(boot_samples, 100.0 * alpha))
    hi_90 = float(np.percentile(boot_samples, 100.0 * (1.0 - alpha)))
    p_low = float(np.mean(boot_samples <= -margin))
    p_high = float(np.mean(boot_samples >= margin))
    p_tost = max(p_low, p_high)
    passed = (lo_90 > -margin) and (hi_90 < margin)
    return {
        "point": float(point),
        "margin": float(margin),
        "alpha": float(alpha),
        "ci_1_minus_2alpha": [lo_90, hi_90],
        "p_low": p_low,
        "p_high": p_high,
        "p_tost": p_tost,
        "equivalent": bool(passed),
    }


def cluster_seed_bootstrap(
    values: np.ndarray,
    clusters: Sequence[str | int],
    *,
    statistic: Callable[[np.ndarray], float] | None = None,
    n_draws: int = 10_000,
    seed: int = 20261225,
    resample_seeds: bool = True,
    tost_margin: float | None = None,
    scale: float = 100.0,
) -> Dict[str, object]:
    """Paired cluster x seed bootstrap.

    Parameters
    ----------
    values:
        Shape (n_seeds, n_items) or (n_items,) array of per-item outcomes (proportions or diffs).
        If 1D, treated as n_seeds = 1 without seed resampling.
    clusters:
        Length n_items cluster labels (e.g., database ID, table ID, problem family, prompt group).
    statistic:
        Optional function mapping resampled array (n_seeds, n_items_resampled) -> float.
        Defaults to overall mean * scale.
    n_draws:
        Number of bootstrap draws (default 10,000).
    scale:
        Multiplier (100.0 converts proportions to percentage points pp).
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
        resample_seeds = False
    n_seeds, n_items = arr.shape[:2]
    assert len(clusters) == n_items and n_items > 0

    uniq_clusters: List[str | int] = []
    cluster_to_idx: Dict[str | int, List[int]] = {}
    for idx, c in enumerate(clusters):
        if c not in cluster_to_idx:
            cluster_to_idx[c] = []
            uniq_clusters.append(c)
        cluster_to_idx[c].append(idx)

    n_clusters = len(uniq_clusters)
    # Precompute cluster sums and counts for blazing-fast mean bootstrap when statistic is None
    if statistic is None:
        c_sums = np.zeros((n_seeds, n_clusters), dtype=np.float64)
        c_cnts = np.zeros(n_clusters, dtype=np.float64)
        for ci, c in enumerate(uniq_clusters):
            idxs = cluster_to_idx[c]
            c_sums[:, ci] = arr[:, idxs].sum(axis=1)
            c_cnts[ci] = len(idxs)
        point = float(c_sums.sum() / (n_seeds * c_cnts.sum()) * scale)
        per_seed = [float(c_sums[s].sum() / c_cnts.sum() * scale) for s in range(n_seeds)]

        rng = np.random.default_rng(seed)
        # Draw cluster multiplicities via multinomial in batches to keep memory small
        draws = np.empty(n_draws, dtype=np.float64)
        batch = 2000
        for start in range(0, n_draws, batch):
            b = min(batch, n_draws - start)
            # Multinomial counts per cluster: shape (b, n_clusters)
            w = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=b).astype(np.float64)
            denom = w @ c_cnts  # (b,)
            if resample_seeds and n_seeds > 1:
                sw = rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=b).astype(np.float64)
                # (b, n_seeds) @ (n_seeds, n_clusters) -> (b, n_clusters)
                num = np.sum((sw @ c_sums) * w, axis=1)
                draws[start : start + b] = (num / (n_seeds * denom)) * scale
            else:
                # Mean over fixed seeds
                mean_c_sums = c_sums.mean(axis=0)  # (n_clusters,)
                num = w @ mean_c_sums
                draws[start : start + b] = (num / denom) * scale

        # Leave-one-cluster-out (LOCO)
        loco = []
        if n_clusters > 1:
            tot_sum = c_sums.sum()
            tot_cnt = c_cnts.sum()
            for ci in range(n_clusters):
                rem_cnt = tot_cnt - c_cnts[ci]
                if rem_cnt > 0:
                    rem_val = (tot_sum - c_sums[:, ci].sum()) / (n_seeds * rem_cnt) * scale
                    loco.append(float(rem_val))
        # Leave-one-seed-out (LOSO)
        loso = []
        if n_seeds > 1:
            for s in range(n_seeds):
                rem = (c_sums.sum() - c_sums[s].sum()) / ((n_seeds - 1) * c_cnts.sum()) * scale
                loso.append(float(rem))
    else:
        point = float(statistic(arr) * scale)
        per_seed = [float(statistic(arr[s : s + 1]) * scale) for s in range(n_seeds)]
        rng = np.random.default_rng(seed)
        c_arrays = [np.asarray(cluster_to_idx[c], dtype=np.int64) for c in uniq_clusters]
        draws = np.empty(n_draws, dtype=np.float64)
        for d in range(n_draws):
            chosen_c = rng.integers(0, n_clusters, size=n_clusters)
            item_idx = np.concatenate([c_arrays[ci] for ci in chosen_c])
            if resample_seeds and n_seeds > 1:
                chosen_s = rng.integers(0, n_seeds, size=n_seeds)
                sub = arr[chosen_s][:, item_idx]
            else:
                sub = arr[:, item_idx]
            draws[d] = float(statistic(sub) * scale)
        loco = []
        if n_clusters > 1:
            for skip in range(n_clusters):
                item_idx = np.concatenate([c_arrays[ci] for ci in range(n_clusters) if ci != skip])
                loco.append(float(statistic(arr[:, item_idx]) * scale))
        loso = []
        if n_seeds > 1:
            for skip in range(n_seeds):
                s_idx = [s for s in range(n_seeds) if s != skip]
                loso.append(float(statistic(arr[s_idx]) * scale))

    lo, hi = bootstrap_ci(draws, alpha=0.05)
    # Two-sided bootstrap p-value against 0
    p_two = float(2.0 * min(np.mean(draws <= 0.0), np.mean(draws >= 0.0)))
    p_two = min(1.0, max(p_two, 1.0 / (n_draws + 1)))

    res: Dict[str, object] = {
        "point": point,
        "ci95": [lo, hi],
        "se": float(np.std(draws, ddof=1)),
        "p_two_sided": p_two,
        "n_items": int(n_items),
        "n_clusters": int(n_clusters),
        "n_seeds": int(n_seeds),
        "per_seed": per_seed,
        "loco_range": [min(loco), max(loco)] if loco else None,
        "loso_range": [min(loso), max(loso)] if loso else None,
    }
    if tost_margin is not None:
        res["tost"] = tost_from_bootstrap(point, draws, tost_margin)
    return res


def deployment_metrics(
    ok_order0: np.ndarray,
    ok_order1: np.ndarray,
    clusters: Sequence[str | int],
    *,
    n_draws: int = 10_000,
    seed: int = 20261225,
) -> Dict[str, object]:
    """Compute A (order-avg), F (worst fixed order, recomputed per draw), R (both-order), W (switch).

    Verifies exact binary identity R == A - W/2.
    Inputs have shape (n_seeds, n_items) or (n_items,) with binary {0, 1} values.
    """
    y0 = np.asarray(ok_order0, dtype=np.float64)
    y1 = np.asarray(ok_order1, dtype=np.float64)
    if y0.ndim == 1:
        y0, y1 = y0[None, :], y1[None, :]
    assert y0.shape == y1.shape
    a_mat = 0.5 * (y0 + y1)
    r_mat = y0 * y1
    w_mat = np.abs(y0 - y1)
    # Exact binary identity check
    max_id_err = float(np.max(np.abs(r_mat - (a_mat - 0.5 * w_mat))))
    assert max_id_err < 1e-12, f"Binary identity R = A - W/2 failed: {max_id_err}"

    # Worst-order F must recompute min(mean(y0), mean(y1)) inside every bootstrap resample
    stacked = np.stack([y0, y1], axis=-1)  # (n_seeds, n_items, 2)

    def _worst_order(sub: np.ndarray) -> float:
        m0 = float(sub[..., 0].mean())
        m1 = float(sub[..., 1].mean())
        return min(m0, m1)

    return {
        "A": cluster_seed_bootstrap(a_mat, clusters, n_draws=n_draws, seed=seed),
        "F": cluster_seed_bootstrap(stacked, clusters, statistic=_worst_order, n_draws=n_draws, seed=seed),
        "R": cluster_seed_bootstrap(r_mat, clusters, n_draws=n_draws, seed=seed),
        "W": cluster_seed_bootstrap(w_mat, clusters, n_draws=n_draws, seed=seed),
        "order0_mean_pp": float(y0.mean() * 100.0),
        "order1_mean_pp": float(y1.mean() * 100.0),
        "identity_err": max_id_err,
    }


def c2_conditional_interaction(
    d_plus_x: np.ndarray,
    d_plus_y: np.ndarray,
    d_minus_x: np.ndarray,
    d_minus_y: np.ndarray,
    clusters: Sequence[str | int],
    *,
    n_draws: int = 10_000,
    seed: int = 20261225,
    global_tost_margin: float = 2.0,
) -> Dict[str, object]:
    """Compute Plan A C2 normalized 4-cell interaction I and global balance equivalence.

    Inputs: per-conflict signed differences (winner_first - winner_last) in {-1, 0, +1},
    shape (n_seeds, n_conflicts).
    I = [D(+,X) - D(+,Y) - D(-,X) + D(-,Y)] / 4.
    """
    px = np.asarray(d_plus_x, dtype=np.float64)
    py = np.asarray(d_plus_y, dtype=np.float64)
    mx = np.asarray(d_minus_x, dtype=np.float64)
    my = np.asarray(d_minus_y, dtype=np.float64)
    i_mat = 0.25 * (px - py - mx + my)
    g_plus = 0.5 * (px + py)
    g_minus = 0.5 * (mx + my)
    return {
        "I": cluster_seed_bootstrap(i_mat, clusters, n_draws=n_draws, seed=seed),
        "D_plus_X": cluster_seed_bootstrap(px, clusters, n_draws=n_draws, seed=seed),
        "D_plus_Y": cluster_seed_bootstrap(py, clusters, n_draws=n_draws, seed=seed),
        "D_minus_X": cluster_seed_bootstrap(mx, clusters, n_draws=n_draws, seed=seed),
        "D_minus_Y": cluster_seed_bootstrap(my, clusters, n_draws=n_draws, seed=seed),
        "global_plus": cluster_seed_bootstrap(
            g_plus, clusters, n_draws=n_draws, seed=seed, tost_margin=global_tost_margin
        ),
        "global_minus": cluster_seed_bootstrap(
            g_minus, clusters, n_draws=n_draws, seed=seed, tost_margin=global_tost_margin
        ),
    }


def _self_test() -> None:
    rng = np.random.default_rng(7)
    n_items = 400
    clusters = [f"c{i % 20}" for i in range(n_items)]
    # 1. Binary deployment identity test
    y0 = rng.integers(0, 2, size=(3, n_items))
    y1 = rng.integers(0, 2, size=(3, n_items))
    dep = deployment_metrics(y0, y1, clusters, n_draws=1000)
    assert dep["identity_err"] < 1e-12
    assert dep["R"]["point"] <= dep["F"]["point"] + 1e-9 <= dep["A"]["point"] + 1e-9

    # 2. C2 perfect conditional rule follower: I == 100 pp, global D == 0 pp (TOST passes!)
    ones = np.ones((3, n_items))
    c2 = c2_conditional_interaction(ones, -ones, -ones, ones, clusters, n_draws=1000)
    assert abs(c2["I"]["point"] - 100.0) < 1e-9
    assert abs(c2["global_plus"]["point"]) < 1e-9
    assert c2["global_plus"]["tost"]["equivalent"] is True

    # 3. C2 fixed first-slot copier: I == 0 pp, global D == 100 pp (TOST fails!)
    c2_fixed = c2_conditional_interaction(ones, ones, ones, ones, clusters, n_draws=1000)
    assert abs(c2_fixed["I"]["point"]) < 1e-9
    assert abs(c2_fixed["global_plus"]["point"] - 100.0) < 1e-9
    assert c2_fixed["global_plus"]["tost"]["equivalent"] is False

    # 4. Holm-Bonferroni check
    adj = holm_bonferroni([0.04, 0.01, 0.03])
    assert abs(adj[1] - 0.03) < 1e-12 and abs(adj[2] - 0.06) < 1e-12 and abs(adj[0] - 0.06) < 1e-12
    print("stats.py self-test PASSED", flush=True)


if __name__ == "__main__":
    _self_test()
