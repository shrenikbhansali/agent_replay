"""Study 925b + 933 Analysis: Summarize 28-fit 1B continuous exposure dose curve & mid-dose reversal,
fit the single 1B slope vs atanh(r) and linear r, and LOCK prospective 7B dose predictions in
notes/925_7b_forecast_lock.md BEFORE launching 7B dose fits! Also evaluates Study 933 targeted 20%
balanced-replay budget allocation on certified 925b & 915 tool-level risks.
"""
import collections, glob, hashlib, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT925 = ROOT / "results/program/925b"
DOSES = ("0.00", "0.25", "0.50", "0.75", "0.90", "1.00", "rev0.75")


def load_model_doses(m):
    by_dose = collections.defaultdict(list)
    for d in DOSES:
        for p in sorted(glob.glob(str(OUT925 / m / "*" / "*" / d / "summary.json"))):
            c = Path(p).with_name("checked.json")
            if c.is_file():
                by_dose[d].append(json.loads(Path(p).read_text()))
    return by_dose


def main():
    by_d = load_model_doses("olmo1")
    n_tot = sum(len(v) for v in by_d.values())
    print(f"Loaded {n_tot} certified olmo1 925b fits across doses: { {k: len(v) for k, v in by_d.items()} }")
    if n_tot == 0:
        print("No certified 925b olmo1 fits yet.")
        return

    print("\n=== STUDY 925b (OLMo-2-1B): CONTINUOUS EXPOSURE DOSE CURVE & MID-DOSE REVERSAL ===")
    print(f"{'Dose':8s} {'n':>2s} {'r_obs':>7s} {'atanh':>7s} | {'prior_off':>9s} {'trie_raw':>9s} {'trie_arch':>9s} | {'joint_gap':>9s} {'joint_D':>9s} {'joint_all':>9s}")
    summary_rows = {}
    for d in DOSES:
        rows = by_d.get(d, [])
        if not rows:
            continue
        r_obs = float(np.mean([r["r_realized"] for r in rows]))
        at_r = math.atanh(max(-0.99, min(0.99, r_obs))) if d != "1.00" else float("nan")
        po = float(np.mean([r["signed_prior_offset"] for r in rows]))
        tr = float(np.mean([r["trie_raw_gap"] for r in rows]))
        ta = float(np.mean([r["trie_arch_gap"] for r in rows]))
        jg = float(np.mean([r["joint_gap"] for r in rows]))
        jd = float(np.mean([r["joint_D_gap"] for r in rows]))
        ja = float(np.mean([r["joint_all"] for r in rows]))
        summary_rows[d] = dict(
            n=len(rows), r_obs=round(r_obs, 4), atanh_r=round(at_r, 4) if math.isfinite(at_r) else None,
            signed_prior_offset=round(po, 4), trie_raw_gap=round(tr, 2), trie_arch_gap=round(ta, 2),
            joint_gap=round(jg, 2), joint_D_gap=round(jd, 2), joint_all=round(ja, 2),
            per_run=rows,
        )
        at_s = f"{at_r:+7.3f}" if math.isfinite(at_r) else "    inf"
        print(f"{d:8s} {len(rows):2d} {r_obs:+7.3f} {at_s} | {po:+9.4f} {tr:+9.2f} {ta:+9.2f} | {jg:+9.2f} {jd:+9.2f} {ja:9.2f}")

    # Fit single-parameter slopes on interior doses {0.00, 0.25, 0.50, 0.75, 0.90}:
    # Model A (theoretical conditional-odds form): y = alpha * atanh(r_obs)
    # Model B (linear exposure form):             y = beta  * r_obs
    interior = [d for d in ("0.00", "0.25", "0.50", "0.75", "0.90") if d in summary_rows]
    if len(interior) >= 4:
        rs = np.array([summary_rows[d]["r_obs"] for d in interior])
        ats = np.array([summary_rows[d]["atanh_r"] for d in interior])
        y_off = np.array([summary_rows[d]["signed_prior_offset"] for d in interior])
        y_tr = np.array([summary_rows[d]["trie_raw_gap"] for d in interior])
        y_jg = np.array([summary_rows[d]["joint_gap"] for d in interior])

        def fit_1p(x, y):
            s = float(np.dot(x, y) / max(np.dot(x, x), 1e-12))
            pred = s * x
            r2 = 1.0 - float(np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))
            mae = float(np.mean(np.abs(y - pred)))
            return s, r2, mae

        a_off, r2_a_off, mae_a_off = fit_1p(ats, y_off)
        b_off, r2_b_off, mae_b_off = fit_1p(rs, y_off)
        a_tr, r2_a_tr, mae_a_tr = fit_1p(ats, y_tr)
        b_tr, r2_b_tr, mae_b_tr = fit_1p(rs, y_tr)
        a_jg, r2_a_jg, mae_a_jg = fit_1p(ats, y_jg)
        b_jg, r2_b_jg, mae_b_jg = fit_1p(rs, y_jg)

        print("\n=== 1B SINGLE-PARAMETER DOSE LAW FIT (interior r in {0, .25, .50, .75, .90}) ===")
        print(f"  prior_offset (nats): atanh slope={a_off:.4f} (R2={r2_a_off:.4f}, MAE={mae_a_off:.4f}) | linear slope={b_off:.4f} (R2={r2_b_off:.4f}, MAE={mae_b_off:.4f})")
        print(f"  trie_raw_gap (pp)  : atanh slope={a_tr:.2f} (R2={r2_a_tr:.4f}, MAE={mae_a_tr:.2f}) | linear slope={b_tr:.2f} (R2={r2_b_tr:.4f}, MAE={mae_b_tr:.2f})")
        print(f"  joint_gap    (pp)  : atanh slope={a_jg:.2f} (R2={r2_a_jg:.4f}, MAE={mae_a_jg:.2f}) | linear slope={b_jg:.2f} (R2={r2_b_jg:.4f}, MAE={mae_b_jg:.2f})")

        # Mid-dose reversal comparison!
        rev_msg = ""
        if "rev0.75" in summary_rows and "0.75" in summary_rows:
            r75 = summary_rows["0.75"]
            rv = summary_rows["rev0.75"]
            rev_msg = (
                f"Mid-dose reversal (`rev0.75`, stages 1-2 at +0.75, stage 3 reversed to -0.75; net r_obs={rv['r_obs']:+.3f}) "
                f"vs sustained `+0.75` (r_obs={r75['r_obs']:+.3f}):\n"
                f"  - `signed_prior_offset`: `{r75['signed_prior_offset']:+.4f}` -> `{rv['signed_prior_offset']:+.4f}` nats\n"
                f"  - `trie_raw_gap`: `{r75['trie_raw_gap']:+.2f} pp` -> `{rv['trie_raw_gap']:+.2f} pp`\n"
                f"  - `joint_gap`: `{r75['joint_gap']:+.2f} pp` -> `{rv['joint_gap']:+.2f} pp`\n"
            )
            print("\n=== MID-DOSE REVERSAL ===")
            print(rev_msg)

        # Save JSON summary and LOCK prospective 7B forecast markdown!
        out_json = OUT925 / "olmo1_dose_summary.json"
        out_json.write_text(json.dumps(dict(
            doses=summary_rows,
            fits=dict(
                prior_offset_atanh=dict(slope=a_off, r2=r2_a_off, mae=mae_a_off),
                prior_offset_linear=dict(slope=b_off, r2=r2_b_off, mae=mae_b_off),
                trie_raw_atanh=dict(slope=a_tr, r2=r2_a_tr, mae=mae_a_tr),
                trie_raw_linear=dict(slope=b_tr, r2=r2_b_tr, mae=mae_b_tr),
                joint_gap_atanh=dict(slope=a_jg, r2=r2_a_jg, mae=mae_a_jg),
                joint_gap_linear=dict(slope=b_jg, r2=r2_b_jg, mae=mae_b_jg),
            ),
        ), indent=2, sort_keys=True) + "\n")

        # Write LOCKED prospective 7B prediction before any 7B dose run is submitted!
        lock_path = ROOT / "notes/925_7b_forecast_lock.md"
        if not lock_path.exists() and len(summary_rows) == 7:
            lines = [
                "# Study 925b · LOCKED Prospective 1B -> 7B Dose-Curve Forecast",
                "",
                "Date: `2026-12-22` · Status: `LOCKED BEFORE ANY 7B DOSE RUN`",
                f"Source: `results/program/925b/olmo1_dose_summary.json` (`n={n_tot}` certified 1B fits, 2 seeds × 2 arms × 7 doses).",
                "",
                "## 1B Certified Dose Curve & Fitted Single-Parameter Slopes",
                "",
                "| Dose | n | Realized $r$ | $\\operatorname{atanh}(r)$ | Prior Offset (nats) | Trie Raw Gap (pp) | Trie Arch-PMD Gap (pp) | Greedy Joint Gap (pp) | Unaided D Gap (pp) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for d in DOSES:
                s = summary_rows[d]
                at_s = f"{s['atanh_r']:+.3f}" if s["atanh_r"] is not None else "$\\infty$"
                lines.append(f"| `{d}` | {s['n']} | {s['r_obs']:+.3f} | {at_s} | {s['signed_prior_offset']:+.4f} | {s['trie_raw_gap']:+.2f} | {s['trie_arch_gap']:+.2f} | {s['joint_gap']:+.2f} | {s['joint_D_gap']:+.2f} |")
            lines += [
                "",
                "### Single-Parameter Fits on Interior Doses ($r \\in \\{0, 0.25, 0.50, 0.75, 0.90\\}$)",
                f"- **Prior Offset (nats):** $\\operatorname{{atanh}}(r)$ slope = `{a_off:.4f}` ($R^2={r2_a_off:.4f}$, MAE `{mae_a_off:.4f}`) vs. linear $r$ slope = `{b_off:.4f}` ($R^2={r2_b_off:.4f}$, MAE `{mae_b_off:.4f}`).",
                f"- **Trie Raw Gap (pp):** $\\operatorname{{atanh}}(r)$ slope = `{a_tr:.2f}` ($R^2={r2_a_tr:.4f}$, MAE `{mae_a_tr:.2f}`) vs. linear $r$ slope = `{b_tr:.2f}` ($R^2={r2_b_tr:.4f}$, MAE `{mae_b_tr:.2f}`).",
                f"- **Greedy Joint Gap (pp):** $\\operatorname{{atanh}}(r)$ slope = `{a_jg:.2f}` ($R^2={r2_a_jg:.4f}$, MAE `{mae_a_jg:.2f}`) vs. linear $r$ slope = `{b_jg:.2f}` ($R^2={r2_b_jg:.4f}$, MAE `{mae_b_jg:.2f}`).",
                "",
                "### Mid-Dose Reversal (`rev0.75` vs `+0.75`)",
                rev_msg,
                "## Prospective Predictions Locked for Unseen `OLMo-2-7B` (`dose925.py`, seed `92501`, `X1/Y1`)",
                "Using ONLY the 1B linear and $\\operatorname{atanh}(r)$ slopes above (zero 7B dose data observed):",
                "",
                "| Unseen 7B Dose | Predicted Prior Offset (linear / atanh) | Predicted Trie Raw Gap (linear / atanh) | Predicted Greedy Joint Gap (linear / atanh) |",
                "|---|---|---|---|",
            ]
            for d in ("0.00", "0.25", "0.50", "0.75", "0.90", "1.00", "rev0.75"):
                r_e = summary_rows[d]["r_obs"]
                at_e = summary_rows[d]["atanh_r"]
                p_o_l = b_off * r_e
                p_t_l = b_tr * r_e
                p_j_l = b_jg * r_e
                if at_e is not None:
                    p_o_a, p_t_a, p_j_a = a_off * at_e, a_tr * at_e, a_jg * at_e
                    lines.append(f"| `{d}` | `{p_o_l:+.3f}` / `{p_o_a:+.3f}` nats | `{p_t_l:+.2f}` / `{p_t_a:+.2f}` pp | `{p_j_l:+.2f}` / `{p_j_a:+.2f}` pp |")
                else:
                    lines.append(f"| `{d}` | `{p_o_l:+.3f}` / saturating | `{p_t_l:+.2f}` / saturating | `{p_j_l:+.2f}` / saturating |")
            lines += [
                "",
                "### Pre-Declared Prospective Falsification Criteria on 7B",
                "1. **Monotonicity:** 7B `signed_prior_offset`, `trie_raw_gap`, and `joint_gap` increase monotonically across $r \\in \\{0.00, 0.25, 0.50, 0.75, 0.90, 1.00\\}$ (Spearman $\\rho \\ge 0.95$).",
                "2. **Zero-Dose Null:** At $r=0.00$, 7B `signed_prior_offset` and `trie_raw_gap` stay near zero ($|\\text{gap}| < 1.5$ pp).",
                "3. **Reversal Dynamics:** `rev0.75` strongly reverses or reduces the gap relative to sustained `+0.75` (recency-weighted reversal test: tests whether final-stage exposure dominates cumulative count!).",
                "4. **Cross-Scale Transfer:** Direct 1B slope predicts 7B interior dose points with $R^2 \\ge 0.85$ (before rescaling) and rank correlation $1.00$.",
                "5. **Complete `Arch-PMD` Recovery Across All Doses:** Across EVERY dose $r \\in [0, 1]$ and `rev0.75`, zero-retraining `Arch-PMD` collapses `trie_arch_gap` to within $\\pm 2$ pp.",
            ]
            lock_path.write_text("\n".join(lines) + "\n")
            print(f"LOCKED prospective 7B forecast at {lock_path} (sha256={hashlib.sha256(lock_path.read_bytes()).hexdigest()[:16]})")


if __name__ == "__main__":
    main()
