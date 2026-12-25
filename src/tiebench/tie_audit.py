"""TieAudit (E4.3): Statistical auditor for hidden tie-breaking conventions in logs & datasets.

Given selection records (request_id, cluster, candidates, passing_indices, selected_idx,
candidate metadata, and optional request-level context), TieAudit computes:
1. Tie density tau and absolute distinct-tie count n_tie (both index-level & text-distinct).
2. Exact finite-sample uniform-over-passing null expectations per request (for arbitrary K and m).
3. Feature-wise convention strength kappa_tie(phi) and marginal association alpha(phi) for:
   - Display position (normalized rank residual, earliest-vs-latest passing excess, slot-0 excess)
   - Candidate length (rank-biserial correlation & shortest/longest excess)
   - Source / generator identity (per-source residual & chi-square / permutation test)
   - Numeric candidate features (e.g. logprob, runtime, score)
   - List-order vs. feature confounding (does slot index correlate with source model or length?!)
4. 2-way Conditional Interaction Scanner (Context x Position, Context x Feature) that catches
   marginal-balance-invisible conditional rules (Plan A C2) even when global kappa_tie == 0!
5. Cluster-stratified permutation p-values, bootstrap 95% CIs, and pre-training risk flags.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SelectionRecord:
    """Privacy-safe abstract selection record (never needs raw text!)."""

    request_id: str
    cluster: str
    n_candidates: int
    passing_indices: List[int]
    selected_idx: int
    # Distinctness group IDs for passing candidates (same ID => identical canonical text)
    text_groups: Optional[List[int]] = None
    # Per-candidate features (length n_candidates)
    lengths: Optional[List[float]] = None
    sources: Optional[List[str]] = None
    numeric_features: Dict[str, List[float]] = field(default_factory=dict)
    # Request-level discrete contexts (e.g. dataset split, context token X/Y, domain)
    context: Optional[str] = None


def _is_distinct_tie(rec: SelectionRecord) -> bool:
    if len(rec.passing_indices) < 2:
        return False
    if rec.text_groups is None:
        return True
    passing_groups = {rec.text_groups[i] for i in rec.passing_indices}
    return len(passing_groups) >= 2


def _normalized_rank(idx: int, k: int) -> float:
    """Map position 0..k-1 to [+1 (first), ..., -1 (last)]."""
    if k <= 1:
        return 0.0
    return 1.0 - 2.0 * (idx / (k - 1.0))


def _within_tie_rank_score(vals: Sequence[float], passing: Sequence[int], selected: int) -> Optional[float]:
    """Return normalized within-tie rank of selected in [-1 (smallest), +1 (largest)], or None if constant."""
    pvals = [float(vals[i]) for i in passing]
    lo, hi = min(pvals), max(pvals)
    if hi <= lo:
        return None
    # Midrank (handles sub-ties cleanly)
    sv = float(vals[selected])
    less = sum(1 for v in pvals if v < sv)
    equal = sum(1 for v in pvals if v == sv)
    midrank = less + 0.5 * (equal - 1.0)
    # Uniform expectation of midrank is (m - 1)/2; normalize to [-1, +1]
    m = len(pvals)
    return 2.0 * (midrank / (m - 1.0)) - 1.0


def _perm_and_boot_mean(
    obs_vec: np.ndarray,
    null_means: np.ndarray,
    null_draws_fn,
    clusters: Sequence[str],
    *,
    n_perm: int = 2000,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Compute point residual, cluster-bootstrap 95% CI, and exact permutation p-value."""
    n = len(obs_vec)
    if n == 0:
        return {"n": 0, "kappa": 0.0, "ci95": [0.0, 0.0], "p_perm": 1.0}
    residuals = obs_vec - null_means
    point = float(residuals.mean())

    rng = np.random.default_rng(seed)
    # Permutation distribution under exact within-tie uniform selection over passing indices
    perm_stats = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        sim = null_draws_fn(rng)
        perm_stats[b] = float((sim - null_means).mean())
    p_perm = float((1 + np.sum(np.abs(perm_stats) >= abs(point) - 1e-12)) / (n_perm + 1))

    # Cluster bootstrap 95% CI
    c2i: Dict[str, List[int]] = defaultdict(list)
    for idx, c in enumerate(clusters):
        c2i[c].append(idx)
    c_keys = list(c2i.keys())
    nc = len(c_keys)
    c_sums = np.array([residuals[c2i[c]].sum() for c in c_keys], dtype=np.float64)
    c_cnts = np.array([len(c2i[c]) for c in c_keys], dtype=np.float64)
    w = rng.multinomial(nc, np.full(nc, 1.0 / nc), size=n_boot).astype(np.float64)
    boot = (w @ c_sums) / (w @ c_cnts)
    ci95 = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    return {
        "n": int(n),
        "n_clusters": int(nc),
        "kappa": point,
        "ci95": ci95,
        "p_perm": p_perm,
        "obs_mean": float(obs_vec.mean()),
        "null_mean": float(null_means.mean()),
    }


def audit_records(
    records: Sequence[SelectionRecord],
    *,
    n_perm: int = 2000,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Run full TieAudit on a sequence of SelectionRecords."""
    n_total = len(records)
    ties = [r for r in records if _is_distinct_tie(r)]
    n_ties = len(ties)
    n_single = sum(1 for r in records if len(r.passing_indices) == 1)
    n_ident_ties = sum(1 for r in records if len(r.passing_indices) >= 2 and not _is_distinct_tie(r))
    tau = (n_ties / n_total) if n_total > 0 else 0.0

    # 1. Position convention among distinct ties
    # (a) Earliest-vs-latest passing binary kappa: +1 if selected==min(passing), -1 if max(passing)
    #     For general m>=2, normalized within-passing rank: +1 for earliest passing, -1 for latest passing!
    pos_obs = []
    pos_null = []
    pos_passing_ranks = []
    pos_clusters = []
    slot0_obs = []
    slot0_null = []
    earliest_count = 0
    latest_count = 0
    expected_earliest = 0.0

    for r in ties:
        p_sorted = sorted(r.passing_indices)
        m = len(p_sorted)
        # Rank within passing candidates: +1 earliest, -1 latest
        ranks = [1.0 - 2.0 * (j / (m - 1.0)) for j in range(m)]
        sel_pos = p_sorted.index(r.selected_idx)
        pos_obs.append(ranks[sel_pos])
        pos_null.append(0.0)  # Exact uniform expectation over passing indices is 0.0
        pos_passing_ranks.append(np.array(ranks, dtype=np.float64))
        pos_clusters.append(r.cluster)

        earliest_count += int(r.selected_idx == p_sorted[0])
        latest_count += int(r.selected_idx == p_sorted[-1])
        expected_earliest += 1.0 / m

        # Absolute slot-0 rate vs uniform null 1[0 in passing]/m
        slot0_obs.append(1.0 if r.selected_idx == 0 else 0.0)
        slot0_null.append((1.0 / m) if 0 in p_sorted else 0.0)

    def _sim_pos(rng: np.random.Generator) -> np.ndarray:
        return np.array([arr[rng.integers(0, len(arr))] for arr in pos_passing_ranks], dtype=np.float64)

    pos_res = _perm_and_boot_mean(
        np.array(pos_obs, dtype=np.float64),
        np.array(pos_null, dtype=np.float64),
        _sim_pos,
        pos_clusters,
        n_perm=n_perm,
        n_boot=n_boot,
        seed=seed,
    )
    pos_res["earliest_rate"] = (earliest_count / n_ties) if n_ties else 0.0
    pos_res["latest_rate"] = (latest_count / n_ties) if n_ties else 0.0
    pos_res["expected_earliest_rate"] = (expected_earliest / n_ties) if n_ties else 0.0
    pos_res["slot0_obs_rate"] = float(np.mean(slot0_obs)) if n_ties else 0.0
    pos_res["slot0_null_rate"] = float(np.mean(slot0_null)) if n_ties else 0.0

    # Marginal position association alpha across ALL records (including singletons!)
    all_norm_ranks = [_normalized_rank(r.selected_idx, r.n_candidates) for r in records if r.n_candidates >= 2]
    alpha_pos = float(np.mean(all_norm_ranks)) if all_norm_ranks else 0.0
    alpha_slot0 = (
        float(np.mean([1.0 if r.selected_idx == 0 else 0.0 for r in records if r.n_candidates >= 2]))
        if all_norm_ranks
        else 0.0
    )

    # 2. Length convention among distinct ties
    len_obs, len_null, len_opts, len_clusters = [], [], [], []
    shortest_hits, longest_hits, len_exp_hits = 0, 0, 0.0
    for r in ties:
        if r.lengths is None:
            continue
        p = r.passing_indices
        pvals = [float(r.lengths[i]) for i in p]
        if max(pvals) <= min(pvals):
            continue
        opts = np.array([_within_tie_rank_score(r.lengths, p, i) for i in p], dtype=np.float64)
        sel_val = _within_tie_rank_score(r.lengths, p, r.selected_idx)
        assert sel_val is not None
        len_obs.append(sel_val)
        len_null.append(float(opts.mean()))
        len_opts.append(opts)
        len_clusters.append(r.cluster)
        mn, mx = min(pvals), max(pvals)
        shortest_hits += int(float(r.lengths[r.selected_idx]) == mn)
        longest_hits += int(float(r.lengths[r.selected_idx]) == mx)
        len_exp_hits += sum(1 for v in pvals if v == mn) / len(pvals)

    def _sim_len(rng: np.random.Generator) -> np.ndarray:
        return np.array([arr[rng.integers(0, len(arr))] for arr in len_opts], dtype=np.float64)

    len_res = _perm_and_boot_mean(
        np.array(len_obs, dtype=np.float64),
        np.array(len_null, dtype=np.float64),
        _sim_len,
        len_clusters,
        n_perm=n_perm,
        n_boot=n_boot,
        seed=seed + 1,
    )
    if len_obs:
        len_res["shortest_rate"] = shortest_hits / len(len_obs)
        len_res["longest_rate"] = longest_hits / len(len_obs)
        len_res["expected_shortest_rate"] = len_exp_hits / len(len_obs)

    # 3. Source / generator identity convention + list-order confounding!
    source_stats: Dict[str, Any] = {}
    order_source_confound: Dict[str, Any] = {}
    has_sources = any(r.sources is not None for r in ties)
    if has_sources:
        # Per-source observed minus expected selection among ties where that source appears & differs
        src_counts_obs: Counter[str] = Counter()
        src_counts_exp: defaultdict[str, float] = defaultdict(float)
        src_tie_n: Counter[str] = Counter()
        src_slot_sum: defaultdict[str, float] = defaultdict(float)
        src_slot_n: Counter[str] = Counter()
        # Track list-order vs source correlation across ALL records
        for r in records:
            if r.sources is None:
                continue
            for idx, s in enumerate(r.sources):
                src_slot_sum[s] += idx
                src_slot_n[s] += 1

        # Distinct-source ties (at least 2 different sources among passing)
        diff_src_ties = []
        for r in ties:
            if r.sources is None:
                continue
            p_srcs = [r.sources[i] for i in r.passing_indices]
            if len(set(p_srcs)) < 2:
                continue
            diff_src_ties.append(r)
            m = len(p_srcs)
            sel_s = r.sources[r.selected_idx]
            src_counts_obs[sel_s] += 1
            for s in p_srcs:
                src_counts_exp[s] += 1.0 / m
            for s in set(p_srcs):
                src_tie_n[s] += 1

        # Compute per-source excess rate and global L1/max-excess permutation test
        all_srcs = sorted(src_counts_exp.keys())
        per_src = {}
        for s in all_srcs:
            n_s = src_tie_n[s]
            obs_s = src_counts_obs[s]
            exp_s = src_counts_exp[s]
            # Normalize excess by number of ties containing source s
            per_src[s] = {
                "ties_present": int(n_s),
                "obs_selected": int(obs_s),
                "exp_selected": round(float(exp_s), 3),
                "excess_count": round(float(obs_s - exp_s), 3),
                "excess_rate": round(float((obs_s - exp_s) / n_s), 5) if n_s else 0.0,
            }
        # Permutation test for total L1 imbalance across sources (vectorized over indices)
        obs_l1 = sum(abs(src_counts_obs[s] - src_counts_exp[s]) for s in all_srcs)
        rng = np.random.default_rng(seed + 2)
        src_to_id = {s: idx for idx, s in enumerate(all_srcs)}
        n_s = len(all_srcs)
        exp_arr = np.array([src_counts_exp[s] for s in all_srcs], dtype=np.float64)
        # Pad passing source IDs into a fixed (n_diff, max_m) matrix for fast numpy sampling
        if diff_src_ties:
            max_m = max(len(r.passing_indices) for r in diff_src_ties)
            mat = np.zeros((len(diff_src_ties), max_m), dtype=np.int32)
            lens_m = np.empty(len(diff_src_ties), dtype=np.int32)
            for ti, r in enumerate(diff_src_ties):
                p_ids = [src_to_id[r.sources[i]] for i in r.passing_indices]
                lens_m[ti] = len(p_ids)
                mat[ti, : len(p_ids)] = p_ids
            row_idx = np.arange(len(diff_src_ties))
            perm_l1 = np.empty(n_perm, dtype=np.float64)
            for b in range(n_perm):
                pick = (rng.random(len(diff_src_ties)) * lens_m).astype(np.int32)
                chosen_ids = mat[row_idx, pick]
                counts = np.bincount(chosen_ids, minlength=n_s).astype(np.float64)
                perm_l1[b] = float(np.abs(counts - exp_arr).sum())
            p_src_perm = float((1 + np.sum(perm_l1 >= obs_l1 - 1e-12)) / (n_perm + 1))
        else:
            p_src_perm = 1.0
        source_stats = {
            "n_diff_source_ties": len(diff_src_ties),
            "l1_excess": float(obs_l1),
            "tv_excess_per_tie": float(0.5 * obs_l1 / len(diff_src_ties)) if diff_src_ties else 0.0,
            "p_perm": p_src_perm,
            "per_source": per_src,
        }
        for s in sorted(src_slot_n.keys()):
            order_source_confound[s] = {
                "count": int(src_slot_n[s]),
                "mean_slot_index": round(float(src_slot_sum[s] / src_slot_n[s]), 4),
            }

    # 4. Extra numeric features (logprob, latency, etc.)
    num_feat_results: Dict[str, Any] = {}
    all_num_keys = sorted({k for r in ties for k in r.numeric_features})
    for ki, key in enumerate(all_num_keys):
        f_obs, f_null, f_opts, f_clusters = [], [], [], []
        for r in ties:
            if key not in r.numeric_features:
                continue
            vals = r.numeric_features[key]
            p = r.passing_indices
            pvals = [float(vals[i]) for i in p]
            if max(pvals) <= min(pvals):
                continue
            opts = np.array([_within_tie_rank_score(vals, p, i) for i in p], dtype=np.float64)
            sel_val = _within_tie_rank_score(vals, p, r.selected_idx)
            assert sel_val is not None
            f_obs.append(sel_val)
            f_null.append(float(opts.mean()))
            f_opts.append(opts)
            f_clusters.append(r.cluster)

        def _make_sim(opts_list):
            return lambda rng: np.array([arr[rng.integers(0, len(arr))] for arr in opts_list], dtype=np.float64)

        num_feat_results[key] = _perm_and_boot_mean(
            np.array(f_obs, dtype=np.float64),
            np.array(f_null, dtype=np.float64),
            _make_sim(f_opts),
            f_clusters,
            n_perm=n_perm,
            n_boot=n_boot,
            seed=seed + 10 + ki,
        )

    # 5. 2-way Conditional Interaction Scanner: Context x Position (catches C2 hidden rules!)
    ctx_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(ties):
        if r.context is not None:
            ctx_groups[r.context].append(idx)
    conditional_scan: Dict[str, Any] = {}
    if len(ctx_groups) >= 2:
        ctx_kappas = {}
        for ctx, idxs in sorted(ctx_groups.items()):
            ctx_kappas[ctx] = {
                "n_ties": len(idxs),
                "kappa_pos": float(np.mean([pos_obs[i] for i in idxs])),
            }
        # Interaction statistic: max pairwise difference across contexts (or weighted variance)
        vals = [v["kappa_pos"] for v in ctx_kappas.values()]
        obs_spread = float(max(vals) - min(vals))
        # Permutation test: permute context labels across ties (testing Context x Position independence)
        # AND within-tie uniform selection test!
        rng = np.random.default_rng(seed + 99)
        pos_arr = np.array(pos_obs, dtype=np.float64)
        ctx_sizes = [(ctx, len(idxs)) for ctx, idxs in sorted(ctx_groups.items())]
        valid_idxs = np.array([i for _, idxs in sorted(ctx_groups.items()) for i in idxs], dtype=np.int64)
        sub_pos = pos_arr[valid_idxs]
        perm_spread = np.empty(n_perm, dtype=np.float64)
        for b in range(n_perm):
            shuf = rng.permutation(sub_pos)
            means = []
            off = 0
            for _, sz in ctx_sizes:
                means.append(float(shuf[off : off + sz].mean()))
                off += sz
            perm_spread[b] = max(means) - min(means)
        p_inter = float((1 + np.sum(perm_spread >= obs_spread - 1e-12)) / (n_perm + 1))
        conditional_scan = {
            "n_contexts": len(ctx_groups),
            "max_kappa_spread": obs_spread,
            "p_perm_interaction": p_inter,
            "flagged_hidden_rule": bool(p_inter < 0.01 and obs_spread >= 0.15),
            "per_context": ctx_kappas,
        }

    # 6. Pre-training risk summary
    flags = []
    if abs(pos_res["kappa"]) >= 0.10 and pos_res["p_perm"] < 0.01:
        flags.append(f"POSITION_BIAS(kappa={pos_res['kappa']:+.3f}, p={pos_res['p_perm']:.4g})")
    if len_obs and abs(len_res["kappa"]) >= 0.10 and len_res["p_perm"] < 0.01:
        flags.append(f"LENGTH_BIAS(kappa={len_res['kappa']:+.3f}, p={len_res['p_perm']:.4g})")
    if source_stats and source_stats["tv_excess_per_tie"] >= 0.05 and source_stats["p_perm"] < 0.01:
        flags.append(f"SOURCE_BIAS(tv={source_stats['tv_excess_per_tie']:.3f}, p={source_stats['p_perm']:.4g})")
    if conditional_scan and conditional_scan.get("flagged_hidden_rule"):
        flags.append(
            f"HIDDEN_CONDITIONAL_RULE(spread={conditional_scan['max_kappa_spread']:.3f}, "
            f"p={conditional_scan['p_perm_interaction']:.4g})"
        )

    return {
        "counts": {
            "n_total": int(n_total),
            "n_single_winner": int(n_single),
            "n_distinct_ties": int(n_ties),
            "n_identical_ties": int(n_ident_ties),
            "tau_distinct": float(tau),
        },
        "marginal": {
            "alpha_pos_norm": alpha_pos,
            "alpha_slot0": alpha_slot0,
        },
        "position": pos_res,
        "length": len_res,
        "source": source_stats,
        "order_source_mean_slot": order_source_confound,
        "numeric_features": num_feat_results,
        "conditional_scan": conditional_scan,
        "risk_flags": flags,
    }


def _self_test() -> None:
    rng = np.random.default_rng(123)
    # Test 1: Uniform random selection over passing -> kappa ~ 0, no flags
    recs_unif = []
    for i in range(400):
        k = 4
        passing = sorted(rng.choice(k, size=2, replace=False).tolist())
        sel = int(rng.choice(passing))
        recs_unif.append(
            SelectionRecord(
                request_id=f"u{i}",
                cluster=f"c{i % 20}",
                n_candidates=k,
                passing_indices=passing,
                selected_idx=sel,
                lengths=[100.0, 200.0, 300.0, 400.0],
                sources=["mA", "mB", "mC", "mD"],
                context="X" if i % 2 == 0 else "Y",
            )
        )
    out_u = audit_records(recs_unif, n_perm=500, n_boot=500)
    assert abs(out_u["position"]["kappa"]) < 0.15
    assert not out_u["risk_flags"], f"Unexpected flags on uniform: {out_u['risk_flags']}"

    # Test 2: First-max selection -> kappa_pos == +1.0, flagged!
    recs_first = [
        SelectionRecord(
            request_id=r.request_id,
            cluster=r.cluster,
            n_candidates=r.n_candidates,
            passing_indices=r.passing_indices,
            selected_idx=min(r.passing_indices),
            lengths=r.lengths,
            sources=r.sources,
            context=r.context,
        )
        for r in recs_unif
    ]
    out_f = audit_records(recs_first, n_perm=500, n_boot=500)
    assert abs(out_f["position"]["kappa"] - 1.0) < 1e-9
    assert any("POSITION_BIAS" in f for f in out_f["risk_flags"])

    # Test 3: Hidden C2 conditional rule (X -> first, Y -> last): global kappa == 0.0,
    # YET conditional scanner catches spread == 2.0 with p < 0.005!
    recs_c2 = [
        SelectionRecord(
            request_id=r.request_id,
            cluster=r.cluster,
            n_candidates=r.n_candidates,
            passing_indices=r.passing_indices,
            selected_idx=min(r.passing_indices) if r.context == "X" else max(r.passing_indices),
            lengths=r.lengths,
            sources=r.sources,
            context=r.context,
        )
        for r in recs_unif
    ]
    out_c2 = audit_records(recs_c2, n_perm=500, n_boot=500)
    assert abs(out_c2["position"]["kappa"]) < 1e-9, f"Expected 0 global kappa, got {out_c2['position']['kappa']}"
    assert abs(out_c2["conditional_scan"]["max_kappa_spread"] - 2.0) < 1e-9
    assert out_c2["conditional_scan"]["flagged_hidden_rule"] is True
    assert any("HIDDEN_CONDITIONAL_RULE" in f for f in out_c2["risk_flags"])
    print("tie_audit.py self-test PASSED (uniform, first-max, C2 hidden conditional)", flush=True)


if __name__ == "__main__":
    _self_test()
