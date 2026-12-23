"""Evaluate the LOCKED 1B -> 7B prospective dose forecast (notes/925_7b_forecast_lock.md)
against the unseen certified OLMo-2-7B 925b dose curve (results/program/925b/olmo7/),
checking all 5 pre-declared prospective falsification criteria, and re-run Study 933 at 7B.
"""
import collections, glob, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOSES = ("0.00", "0.25", "0.50", "0.75", "0.90", "1.00", "rev0.75")


def main():
    s1 = json.loads((ROOT / "results/program/925b/olmo1_dose_summary.json").read_text())
    fits1 = s1["fits"]

    by_d = collections.defaultdict(list)
    for d in DOSES:
        for p in sorted(glob.glob(str(ROOT / "results/program/925b/olmo7" / "*" / "*" / d / "summary.json"))):
            if Path(p).with_name("checked.json").is_file():
                by_d[d].append(json.loads(Path(p).read_text()))

    n_tot = sum(len(v) for v in by_d.values())
    print(f"Loaded {n_tot}/14 certified olmo7 925b fits: { {k: len(v) for k, v in by_d.items()} }")
    if n_tot == 0:
        return

    print("\n=== PROSPECTIVE 7B DOSE CURVE vs LOCKED 1B FORECAST (notes/925_7b_forecast_lock.md) ===")
    print(f"{'Dose':7s} {'n':>2s} {'r_obs':>6s} | {'off_7B':>7s} {'pred_at':>7s} | {'trie_7B':>7s} {'pred_lin':>8s} {'arch_7B':>7s} | {'jnt_7B':>7s} {'pred_at':>7s} {'D_7B':>7s} {'all_7B':>6s}")
    rows7 = {}
    for d in DOSES:
        rs = by_d.get(d, [])
        if not rs:
            continue
        r_obs = float(np.mean([r["r_realized"] for r in rs]))
        at_r = math.atanh(max(-0.99, min(0.99, r_obs))) if d != "1.00" else float("nan")
        po = float(np.mean([r["signed_prior_offset"] for r in rs]))
        tr = float(np.mean([r["trie_raw_gap"] for r in rs]))
        ta = float(np.mean([r["trie_arch_gap"] for r in rs]))
        jg = float(np.mean([r["joint_gap"] for r in rs]))
        jd = float(np.mean([r["joint_D_gap"] for r in rs]))
        ja = float(np.mean([r["joint_all"] for r in rs]))

        p_po = fits1["prior_offset_atanh"]["slope"] * at_r if math.isfinite(at_r) else float("nan")
        p_tr = fits1["trie_raw_linear"]["slope"] * r_obs
        p_jg = fits1["joint_gap_atanh"]["slope"] * at_r if math.isfinite(at_r) else float("nan")
        rows7[d] = dict(
            n=len(rs), r_obs=round(r_obs, 4), atanh_r=round(at_r, 4) if math.isfinite(at_r) else None,
            signed_prior_offset=round(po, 4), trie_raw_gap=round(tr, 2), trie_arch_gap=round(ta, 2),
            joint_gap=round(jg, 2), joint_D_gap=round(jd, 2), joint_all=round(ja, 2),
            pred_off_atanh=round(p_po, 4) if math.isfinite(p_po) else None,
            pred_trie_lin=round(p_tr, 2),
            pred_joint_atanh=round(p_jg, 2) if math.isfinite(p_jg) else None,
        )
        p_po_s = f"{p_po:+7.3f}" if math.isfinite(p_po) else "    sat"
        p_jg_s = f"{p_jg:+7.2f}" if math.isfinite(p_jg) else "    sat"
        print(f"{d:7s} {len(rs):2d} {r_obs:+6.3f} | {po:+7.3f} {p_po_s} | {tr:+7.2f} {p_tr:+8.2f} {ta:+7.2f} | {jg:+7.2f} {p_jg_s} {jd:+7.2f} {ja:6.2f}")

    # Evaluate the 5 pre-declared prospective falsification criteria if all 7 doses are present!
    interior = [d for d in ("0.00", "0.25", "0.50", "0.75", "0.90") if d in rows7]
    if len(interior) == 5 and "1.00" in rows7 and "rev0.75" in rows7:
        # 1) 7B internal atanh vs linear fit
        rs = np.array([rows7[d]["r_obs"] for d in interior])
        ats = np.array([rows7[d]["atanh_r"] for d in interior])
        y_off = np.array([rows7[d]["signed_prior_offset"] for d in interior])
        y_tr = np.array([rows7[d]["trie_raw_gap"] for d in interior])
        y_jg = np.array([rows7[d]["joint_gap"] for d in interior])

        def r2_mae(y, pred):
            r2 = 1.0 - float(np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))
            return round(r2, 4), round(float(np.mean(np.abs(y - pred))), 4)

        def fit1(x, y):
            s = float(np.dot(x, y) / max(np.dot(x, x), 1e-12))
            return round(s, 4), *r2_mae(y, s * x)

        # Direct zero-shot transfer (unrescaled 1B slope!) on unseen 7B interior points:
        tr_jg_at = r2_mae(y_jg, fits1["joint_gap_atanh"]["slope"] * ats)
        tr_jg_lin = r2_mae(y_jg, fits1["joint_gap_linear"]["slope"] * rs)
        tr_tr_at = r2_mae(y_tr, fits1["trie_raw_atanh"]["slope"] * ats)
        tr_tr_lin = r2_mae(y_tr, fits1["trie_raw_linear"]["slope"] * rs)
        tr_off_at = r2_mae(y_off, fits1["prior_offset_atanh"]["slope"] * ats)

        # Own 7B fits:
        f7_off_at = fit1(ats, y_off)
        f7_off_lin = fit1(rs, y_off)
        f7_jg_at = fit1(ats, y_jg)
        f7_jg_lin = fit1(rs, y_jg)
        f7_tr_at = fit1(ats, y_tr)
        f7_tr_lin = fit1(rs, y_tr)

        mono_doses = ("0.00", "0.25", "0.50", "0.75", "0.90", "1.00")
        mono_off = all(rows7[mono_doses[i]]["signed_prior_offset"] < rows7[mono_doses[i + 1]]["signed_prior_offset"] for i in range(5))
        mono_tr = all(rows7[mono_doses[i]]["trie_raw_gap"] < rows7[mono_doses[i + 1]]["trie_raw_gap"] for i in range(5))
        mono_jg = all(rows7[mono_doses[i]]["joint_gap"] < rows7[mono_doses[i + 1]]["joint_gap"] for i in range(5))
        max_arch = max(abs(rows7[d]["trie_arch_gap"]) for d in DOSES)

        print("\n=== PROSPECTIVE 1B -> 7B FALSIFICATION VERDICT ===")
        print(f"  1) Strict monotonicity (0->1.00): prior_off={mono_off}, trie_raw={mono_tr}, joint={mono_jg}")
        print(f"  2) Zero-dose null (r=0.00)      : prior_off={rows7['0.00']['signed_prior_offset']:+.4f}, trie_raw={rows7['0.00']['trie_raw_gap']:+.2f}pp, joint={rows7['0.00']['joint_gap']:+.2f}pp")
        print(f"  3) Mid-dose reversal (rev0.75 vs +0.75): prior_off {rows7['0.75']['signed_prior_offset']:+.3f} -> {rows7['rev0.75']['signed_prior_offset']:+.3f}, joint {rows7['0.75']['joint_gap']:+.2f} -> {rows7['rev0.75']['joint_gap']:+.2f}pp")
        print(f"  4) ZERO-SHOT 1B->7B transfer (unrescaled!):")
        print(f"       joint_gap atanh : R2={tr_jg_at[0]} MAE={tr_jg_at[1]}pp | linear: R2={tr_jg_lin[0]} MAE={tr_jg_lin[1]}pp")
        print(f"       trie_raw  atanh : R2={tr_tr_at[0]} MAE={tr_tr_at[1]}pp | linear: R2={tr_tr_lin[0]} MAE={tr_tr_lin[1]}pp")
        print(f"       prior_off atanh : R2={tr_off_at[0]} MAE={tr_off_at[1]} nats")
        print(f"     Own 7B 1-param fit:")
        print(f"       prior_off atanh : slope={f7_off_at[0]} R2={f7_off_at[1]} vs linear R2={f7_off_lin[1]}")
        print(f"       joint_gap atanh : slope={f7_jg_at[0]} R2={f7_jg_at[1]} vs linear R2={f7_jg_lin[1]}")
        print(f"       trie_raw  atanh : slope={f7_tr_at[0]} R2={f7_tr_at[1]} vs linear R2={f7_tr_lin[1]}")
        print(f"  5) Max |Arch-PMD gap| across all 7 doses: {max_arch:.2f}pp (criterion < 2.0pp: {max_arch < 2.0})")

        (ROOT / "results/program/925b/olmo7_prospective_eval.json").write_text(json.dumps(dict(
            doses=rows7,
            zero_shot_transfer=dict(joint_atanh=tr_jg_at, joint_linear=tr_jg_lin, trie_atanh=tr_tr_at, trie_linear=tr_tr_lin, off_atanh=tr_off_at),
            own_7b_fits=dict(off_atanh=f7_off_at, off_linear=f7_off_lin, joint_atanh=f7_jg_at, joint_linear=f7_jg_lin, trie_atanh=f7_tr_at, trie_linear=f7_tr_lin),
            monotonic=dict(off=mono_off, trie=mono_tr, joint=mono_jg),
            max_abs_arch_gap=max_arch,
        ), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
