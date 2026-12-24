"""Public statistical recomputation for Study 1252 (KaggleDBQA and WikiSQL)."""
import sys

import numpy as np

from bxproof import ROOT, load
import forecast1252 as fc

DOMAINS = ("kaggle", "wiki")
MODELS = ("o37", "qwen3")
ROLES = ("base", "first", "last", "equal")
SEEDS = [119301, 119302, 119303]
LABELS = fc.LABELS


def estimate(x, draw):
    good = np.isfinite(draw)
    defined = int(good.sum())
    if defined == 0:
        return dict(mean=float(x*100), interval=[float("nan"), float("nan")], defined=0)
    return dict(
        mean=float(x*100),
        interval=(np.percentile(draw[good], [2.5, 97.5])*100).tolist(),
        defined=defined,
    )


class Sampler:
    """Cluster bootstrap weighting clusters by item count, sharing draws across models and arms."""
    def __init__(self, groups, rng, seed_weights):
        self.groups, self.codes = np.unique(groups, return_inverse=True)
        m = len(self.groups)
        self.freq = rng.multinomial(m, np.full(m, 1.0/m), size=len(seed_weights))
        self.seeds = seed_weights

    def aggregate_per_seed(self, arr, mask=None):
        """Return (point_per_seed [S], draws_per_seed [R, S]) for array shape [S, N]."""
        use = np.ones(len(self.codes), bool) if mask is None else np.asarray(mask, bool)
        s, pop = arr.shape
        assert s == self.seeds.shape[1] and pop == len(self.codes)
        if not use.any():
            return np.full(s, np.nan), np.full((len(self.seeds), s), np.nan)
        index = self.codes[use]
        m = len(self.groups)
        sizes = self.freq @ np.bincount(index, minlength=m)
        raw = arr[:, use].astype(float)
        totals = np.stack([np.bincount(index, weights=raw[j], minlength=m) for j in range(s)])
        num = self.freq @ totals.T  # [R, S]
        draws = np.divide(num, sizes[:, None], out=np.full_like(num, np.nan), where=sizes[:, None] > 0)
        return raw.mean(1), draws

    def values(self, data, mask=None):
        use = np.ones(len(self.codes), bool) if mask is None else np.asarray(mask, bool)
        s = self.seeds.shape[1]
        pop = len(self.codes)
        assert use.shape == (pop,)
        if not use.any():
            empty = {k: dict(mean=float("nan"), interval=[float("nan"), float("nan")], defined=0, by_seed=[])
                     for k in data}
            return empty, {k: np.full(len(self.seeds), np.nan) for k in data}
        stack = np.stack([np.broadcast_to(v, (s, pop)) for v in data.values()]).astype(float)
        assert np.isfinite(stack).all()
        index = self.codes[use]
        m = len(self.groups)
        sizes = self.freq @ np.bincount(index, minlength=m)
        raw = stack[:, :, use]
        totals = np.stack([np.bincount(index, weights=q, minlength=m) for q in raw.reshape(-1, len(index))])
        num = (self.freq @ totals.T).reshape(-1, len(data), s)
        mixed = np.sum(self.seeds[:, None]*num, axis=2)
        draw = np.divide(mixed, sizes[:, None], out=np.full_like(mixed, np.nan), where=sizes[:, None] > 0)
        out = {}
        for k, (name, row) in enumerate(zip(data, raw, strict=True)):
            out[name] = dict(**estimate(row.mean(), draw[:, k]), by_seed=(row.mean(1)*100).tolist())
        return out, dict(zip(data, draw.T, strict=True))


def leave_one_cluster(values, groups, mask):
    """Leave-one-cluster-out range for mean of values (shape [S, N]) over mask."""
    use = np.asarray(mask, bool)
    g = np.asarray(groups)[use]
    v = values[:, use]
    uniq = np.unique(g)
    if len(uniq) <= 1:
        return None
    means = [float(100.0*v[:, g != u].mean()) for u in uniq]
    return dict(min=min(means), max=max(means), clusters=int(len(uniq)))


def evaluate_cell(env, model, cases, panel_meta, bank_panel, cell_forecast, sampler):
    # Views are ordered 0=oq (OLMo first), 1=qo (Qwen first).
    po, pq = bank_panel["proposals"]["o37"], bank_panel["proposals"]["qwen3"]
    co = np.asarray(po["correct"], int)
    cq = np.asarray(pq["correct"], int)
    vo = np.asarray(po["valid"], int)
    vq = np.asarray(pq["valid"], int)
    mo = np.asarray(po["missing"], int)
    mq = np.asarray(pq["missing"], int)
    n = len(co)
    # b = qwen - olmo (+1 when Qwen wins alone, -1 when OLMo wins alone)
    b = (cq-co).astype(float)
    both_present = (mo == 0) & (mq == 0)
    conflict = (b != 0) & both_present
    both_exec = (vo == 1) & (vq == 1)
    nonempty = np.asarray(panel_meta["nonempty"], bool)
    unique_dom = np.asarray(panel_meta["unique_domain"], bool)
    clean = np.asarray(panel_meta["clean"], bool)
    clusters = np.asarray(panel_meta["clusters"], int)
    conflict_clusters = int(len(np.unique(clusters[conflict]))) if conflict.any() else 0
    inconclusive = int(conflict.sum()) < 10 or conflict_clusters < 2

    f, l = cases["first"], cases["last"]
    F, L = f[..., 0].astype(float), l[..., 0].astype(float)
    # Designate Qwen first (index 1) vs OLMo first (index 0):
    # h = 0.5 * ((F_qo - L_qo) - (F_oq - L_oq))
    h = 0.5*((F[..., 1]-L[..., 1])-(F[..., 0]-L[..., 0]))
    avg_diff = 0.5*((F[..., 0]+F[..., 1])-(L[..., 0]+L[..., 1]))
    np.testing.assert_allclose(avg_diff+h, F[..., 1]-L[..., 1])
    np.testing.assert_allclose(avg_diff-h, F[..., 0]-L[..., 0])
    Fs, Ls = f[..., 4].astype(float), l[..., 4].astype(float)
    h_strict = 0.5*((Fs[..., 1]-Ls[..., 1])-(Fs[..., 0]-Ls[..., 0]))

    # Correct-first advantages for First and Last on conflicts (b=+1 -> Qwen wins -> qo is winner-first):
    d_first = (F[..., 1]-F[..., 0])*b
    d_last = (L[..., 1]-L[..., 0])*b
    np.testing.assert_allclose(0.5*(d_first-d_last), h*b)

    # 1. Conflict analyses & sensitivities
    subsets = dict(
        conflict=conflict,
        executable=conflict & both_exec,
        nonempty=conflict & nonempty,
        unique_domain=conflict & unique_dom,
        clean=conflict & clean,
        o37_only=conflict & (b == -1),
        qwen3_only=conflict & (b == 1),
    )
    comparisons = {}
    for name, mask in subsets.items():
        cnt = int(mask.sum())
        ncl = int(len(np.unique(clusters[mask]))) if cnt else 0
        if cnt == 0:
            comparisons[name] = dict(n=0, clusters=0)
            continue
        fields = dict(
            D=h*b,
            strict=h_strict*b,
            D_first=d_first,
            D_last=d_last,
            aligned=(d_first == 1) & (d_last == -1),
            opposite=(d_first == -1) & (d_last == 1),
            any_switch=(d_first != 0) | (d_last != 0),
        )
        if "equal" in cases:
            E = cases["equal"][..., 0].astype(float)
            fields["D_equal"] = (E[..., 1]-E[..., 0])*b
        if "base" in cases:
            B = cases["base"][..., 0].astype(float)
            fields["D_base"] = (B[..., 1]-B[..., 0])*b
        vals, _ = sampler.values(fields, mask)
        entry = dict(n=cnt, clusters=ncl, **vals)
        if name == "conflict":
            entry["aligned_count"] = int(((d_first == 1) & (d_last == -1))[:, mask].sum())
            entry["opposite_count"] = int(((d_first == -1) & (d_last == 1))[:, mask].sum())
            entry["pairs"] = int(F.shape[0]*cnt)
            entry["leave_one_cluster"] = leave_one_cluster(h*b, clusters, mask)
        comparisons[name] = entry

    # 2. Prospective magnitude H forecast evaluation
    slope = cell_forecast["calibration"]["slope"]
    old_h = cell_forecast["calibration"]["old_h"]/100.0
    subgroups = dict(
        qwen3_only=conflict & (b == 1),
        o37_only=conflict & (b == -1),
        missing=(b != 0) & ~conflict,
        both=(co == 1) & (cq == 1),
        neither=(co == 0) & (cq == 0),
    )
    assert (sum(subgroups.values()) == 1).all()
    parts = {"residual_"+k: v*(h-slope*b) for k, v in subgroups.items()}
    h_fields = dict(
        H=h,
        average=avg_diff,
        qwen_first=avg_diff+h,
        olmo_first=avg_diff-h,
        strict=h_strict,
        signed_gap=b,
        residual=h-slope*b,
        **parts,
    )
    h_stats, h_draws = sampler.values(h_fields)
    assert np.isclose(sum(h_stats[k]["mean"] for k in parts), h_stats["residual"]["mean"])
    # Recompute proposal gap on each resampled test distribution, keeping prior calibrations fixed.
    pred_draws = dict(
        gap=slope*h_draws["signed_gap"],
        zero=np.zeros_like(h_draws["H"]),
        copy=h_draws["signed_gap"],
        constant=np.full_like(h_draws["H"], old_h),
    )
    saved = cell_forecast["predictions"]
    expected = dict(gap=slope*b.mean(), zero=0.0, copy=b.mean(), constant=old_h)
    assert all(np.isclose(100.0*expected[k], saved[k]) for k in LABELS)
    signed_miss = {k: estimate(h.mean()-expected[k], h_draws["H"]-pred_draws[k]) for k in LABELS}
    abs_err_draws = {k: np.abs(h_draws["H"]-pred_draws[k]) for k in LABELS}
    abs_err_exact = {k: abs(h.mean()-expected[k]) for k in LABELS}
    abs_err = {k: estimate(abs_err_exact[k], abs_err_draws[k]) for k in LABELS}
    forecast_eval = dict(
        observed=h_stats,
        predictions=saved,
        signed_miss=signed_miss,
        absolute_error=abs_err,
    )
    # Also unique_domain H sensitivity (excluding WorldSoccerDataBase on Kaggle)
    if not unique_dom.all():
        forecast_eval["unique_domain_H"] = sampler.values(dict(H=h, signed_gap=b, qwen_first=avg_diff+h,
                                                               olmo_first=avg_diff-h), unique_dom)[0]

    # 3. Practical impact (arms, weaker order F, average A, both orders R, recovery K=0, baselines)
    fallback = np.where((vo == 1) & (vq == 0), co, cq).astype(float)
    neither = (co == 0) & (cq == 0)
    both_exec_fail = neither & both_exec & np.asarray(panel_meta["scorable"], bool)
    arms_out = {}
    floor_per_arm = {}
    avg_per_arm = {}
    both_per_arm = {}
    switch_per_arm = {}
    for arm, series in cases.items():
        y = series[..., 0].astype(float)
        st = series[..., 4].astype(float)
        val = series[..., 3].astype(float)
        cut = series[..., 6].astype(float)
        oq, qo = y[..., 0], y[..., 1]
        mean_y = 0.5*(oq+qo)
        both_y = oq*qo
        sw_y = np.abs(oq-qo)
        exact_copy = np.maximum(series[..., 1], series[..., 2]).mean(2)
        stats_all, _ = sampler.values(dict(
            olmo_first=oq, qwen_first=qo, average=mean_y, both_orders=both_y,
            switch=sw_y, valid=val.mean(2), strict=st.mean(2),
            exact_copy=exact_copy, truncated=cut.mean(2),
        ))
        # Nonlinear weaker order F computed within each fit and each bootstrap draw!
        pt_oq, dr_oq = sampler.aggregate_per_seed(oq)
        pt_qo, dr_qo = sampler.aggregate_per_seed(qo)
        f_pt = np.minimum(pt_oq, pt_qo)
        f_dr = np.minimum(dr_oq, dr_qo)
        f_mix = (sampler.seeds*f_dr).sum(1)
        floor_per_arm[arm] = (f_pt, f_dr)
        pt_a, dr_a = sampler.aggregate_per_seed(mean_y)
        avg_per_arm[arm] = (pt_a, dr_a)
        pt_r, dr_r = sampler.aggregate_per_seed(both_y)
        both_per_arm[arm] = (pt_r, dr_r)
        pt_s, dr_s = sampler.aggregate_per_seed(sw_y)
        switch_per_arm[arm] = (pt_s, dr_s)
        stats_all["weaker_order"] = dict(**estimate(f_pt.mean(), f_mix), by_seed=(100.0*f_pt).tolist())
        rec_all = sampler.values(dict(recovery=mean_y), neither)[0]["recovery"] if neither.any() else None
        rec_exec = sampler.values(dict(recovery=mean_y), both_exec_fail)[0]["recovery"] if both_exec_fail.any() else None
        arms_out[arm] = dict(all=stats_all, recovery_neither=rec_all, recovery_both_exec_fail=rec_exec)

    baselines = dict(
        olmo_alone=float(100.0*co.mean()),
        qwen_alone=float(100.0*cq.mean()),
        either_solver=float(100.0*np.maximum(co, cq).mean()),
        fallback=float(100.0*fallback.mean()),
        neither_count=int(neither.sum()),
        both_exec_fail_count=int(both_exec_fail.sum()),
    )

    equal_gains = {}
    if "equal" in cases:
        for label, store in [("weaker_order", floor_per_arm), ("average", avg_per_arm),
                             ("both_orders", both_per_arm), ("switch", switch_per_arm)]:
            ep, ed = store["equal"]
            fp, fd = store["first"]
            lp, ld = store["last"]
            dp = ep-0.5*(fp+lp)
            dd = (sampler.seeds*(ed-0.5*(fd+ld))).sum(1)
            equal_gains[label] = dict(**estimate(dp.mean(), dd), by_seed=(100.0*dp).tolist())
        # Equal vs fallback and Equal vs Base
        fb_pt, fb_dr = sampler.aggregate_per_seed(np.broadcast_to(fallback, F.shape[:2]))
        for metric_name, store in [("weaker_order", floor_per_arm), ("average", avg_per_arm), ("both_orders", both_per_arm)]:
            ep, ed = store["equal"]
            dp = ep-fb_pt
            dd = (sampler.seeds*(ed-fb_dr)).sum(1)
            equal_gains[f"equal_vs_fallback_{metric_name}"] = dict(**estimate(dp.mean(), dd), by_seed=(100.0*dp).tolist())
            if "base" in store:
                bp, bd = store["base"]
                dpb = ep-bp
                ddb = (sampler.seeds*(ed-bd)).sum(1)
                equal_gains[f"equal_vs_base_{metric_name}"] = dict(**estimate(dpb.mean(), ddb), by_seed=(100.0*dpb).tolist())
        if neither.any():
            e_m = cases["equal"][..., 0].astype(float).mean(2)
            fl_m = 0.5*(F.mean(2)+L.mean(2))
            equal_gains["recovery_neither_vs_fl"] = sampler.values(dict(d=e_m-fl_m), neither)[0]["d"]
            if "base" in cases:
                b_m = cases["base"][..., 0].astype(float).mean(2)
                equal_gains["recovery_neither_vs_base"] = sampler.values(dict(d=e_m-b_m), neither)[0]["d"]

    cell_out = dict(
        n=n,
        conflicts=int(conflict.sum()),
        conflict_clusters=conflict_clusters,
        inconclusive=inconclusive,
        comparisons=comparisons,
        forecast=forecast_eval,
        arms=arms_out,
        equal_gains=equal_gains,
        baselines=baselines,
    )
    return cell_out, (abs_err_draws, abs_err_exact)


def report(inv, bank_receipt, frozen_forecasts, runs, rep=10000):
    assert rep >= 1000
    grid = {}
    for j, job in runs.items():
        assert j == job["job"] != job["verifier"]
        model, _, role = job["args"]
        seed = job["seed"]
        assert model in MODELS and role in ROLES and seed in SEEDS
        for env in DOMAINS:
            grid.setdefault(f"{env}/{model}", {}).setdefault(role, {})[seed] = np.asarray(job["outcomes"][env])
    assert grid
    seeds = sorted(next(iter(grid.values()))["first"])
    assert seeds == SEEDS[:len(seeds)] and seeds
    k = len(seeds)
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(1252).spawn(3)]
    seed_weights = rng[0].multinomial(k, np.full(k, 1.0/k), size=rep)/k
    samples = {env: Sampler(inv["panels"][env]["clusters"], gen, seed_weights)
               for env, gen in zip(DOMAINS, rng[1:], strict=True)}
    cells, err_pack = {}, {}
    for key, arms in sorted(grid.items()):
        env, model = key.split("/")
        assert {"first", "last"}.issubset(arms)
        cases = {}
        for role, seed_dict in arms.items():
            if role == "base":
                assert sorted(seed_dict) == [SEEDS[0]]
                cases["base"] = np.stack([seed_dict[SEEDS[0]]]*k)
            else:
                assert sorted(seed_dict) == seeds
                cases[role] = np.stack([seed_dict[s] for s in seeds])
        cells[key], err_pack[key] = evaluate_cell(
            env, model, cases, inv["panels"][env], bank_receipt["panels"][env],
            frozen_forecasts["cells"][key], samples[env],
        )
    full = seeds == SEEDS and set(cells) == {f"{e}/{m}" for e in DOMAINS for m in MODELS} and all(
        set(grid[k]) == set(ROLES) for k in cells
    )
    # 4-cell prospective forecast comparison
    mae_draws = {lab: np.mean([err_pack[k][0][lab] for k in sorted(cells)], axis=0) for lab in LABELS}
    mae_exact = {lab: float(np.mean([err_pack[k][1][lab] for k in sorted(cells)])) for lab in LABELS}
    mae = {lab: estimate(mae_exact[lab], mae_draws[lab]) for lab in LABELS}
    margins = {lab: estimate(mae_exact[lab]-mae_exact["gap"], mae_draws[lab]-mae_draws["gap"])
               for lab in LABELS if lab != "gap"}
    forecast_comparison = dict(mae=mae, baseline_minus_calibrated=margins)

    decisions = {}
    if full:
        all_cells = [cells[f"{e}/{m}"] for e in DOMAINS for m in MODELS]
        conclusive = all(not c["inconclusive"] for c in all_cells)
        transfer = conclusive and all(c["comparisons"]["conflict"]["D"]["interval"][0] > 0 for c in all_cells)
        reversal_point = conclusive and all(
            c["comparisons"]["conflict"]["D_first"]["mean"] > 0 and c["comparisons"]["conflict"]["D_last"]["mean"] < 0
            for c in all_cells
        )
        reversal_ci = conclusive and all(
            c["comparisons"]["conflict"]["D_first"]["interval"][0] > 0 and c["comparisons"]["conflict"]["D_last"]["interval"][1] < 0
            for c in all_cells
        )
        cal_beats_all = all(mae["gap"]["mean"] < mae[lab]["mean"] for lab in LABELS if lab != "gap")
        cal_below_two = mae["gap"]["mean"] < 2.0
        equal_weaker = all(c["equal_gains"]["weaker_order"]["interval"][0] > 0 for c in all_cells)
        decisions = dict(
            conclusive=conclusive,
            transfer=transfer,
            reversal_point=reversal_point,
            reversal_ci=reversal_ci,
            calibration_beats_all=cal_beats_all,
            calibration_below_two=cal_below_two,
            calibration_success=cal_beats_all and cal_below_two,
            equal_weaker_order=equal_weaker,
        )
    return dict(
        seeds=seeds, draws=rep, full=full,
        cells=cells, forecast_comparison=forecast_comparison, decisions=decisions,
    )


def test():
    rng = np.random.default_rng(1252)
    n = 40
    clusters = [i // 5 for i in range(n)]
    co = np.array([0, 1]*20)
    cq = np.array([1, 0]*10 + [1, 1]*10)  # Qwen wins 30, OLMo wins 20 -> gap = +25 pp
    panel_meta = dict(clusters=clusters, nonempty=[1]*n, unique_domain=[1]*n, clean=[1]*n, scorable=[1]*n)
    bank_panel = dict(proposals=dict(
        o37=dict(correct=co.tolist(), valid=co.tolist(), missing=[0]*n),
        qwen3=dict(correct=cq.tolist(), valid=cq.tolist(), missing=[0]*n),
    ))
    # Pure positional copying: First copies slot 0 (oq->o37, qo->qwen3), Last copies slot 1 (oq->qwen3, qo->o37)
    def make_arr(oq_y, qo_y):
        a = np.zeros((3, n, 2, 8))
        a[:, :, 0, 0] = oq_y
        a[:, :, 1, 0] = qo_y
        a[:, :, 0, 4] = oq_y
        a[:, :, 1, 4] = qo_y
        return a
    cases = dict(
        first=make_arr(co, cq),
        last=make_arr(cq, co),
        equal=make_arr(np.maximum(co, cq), np.maximum(co, cq)),
        base=make_arr(cq, cq),
    )
    seed_w = rng.multinomial(3, [1/3]*3, size=1000)/3
    sampler = Sampler(clusters, rng, seed_w)
    gap = (cq-co).mean()
    cell_fc = dict(
        calibration=dict(slope=1.0, old_h=10.0),
        predictions=dict(gap=100.0*gap, zero=0.0, copy=100.0*gap, constant=10.0),
    )
    out, _ = evaluate_cell("kaggle", "o37", cases, panel_meta, bank_panel, cell_fc, sampler)
    assert np.isclose(out["comparisons"]["conflict"]["D"]["mean"], 100.0)
    assert np.isclose(out["comparisons"]["conflict"]["D_first"]["mean"], 100.0)
    assert np.isclose(out["comparisons"]["conflict"]["D_last"]["mean"], -100.0)
    assert np.isclose(out["forecast"]["observed"]["H"]["mean"], 100.0*gap)
    assert np.isclose(out["forecast"]["absolute_error"]["gap"]["mean"], 0.0)
    assert np.isclose(out["equal_gains"]["weaker_order"]["mean"], 50.0)
    print("Verified Study 1252 priority, signed H forecast, MAE, and nonlinear weaker-order statistics.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        name = sys.argv[1]
        root = ROOT/"results/program/1252"
        data = load(root/(name+".json"))
        rebuilt = report(load(root/"inventory.json"), load(root/"bank.json"),
                         load(root/"forecasts.json"), data["runs"])
        assert all(data[k] == v for k, v in rebuilt.items())
        print("Recomputed all Study 1252 estimates, intervals, and decisions for", name)
