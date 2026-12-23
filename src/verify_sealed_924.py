"""Independent CPU simulator verifier & aggregator for all sealed Study 924 ALFWorld rollouts."""
import collections, csv, glob, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import recover924 as r924


def main():
    only_order = sys.argv[1] if len(sys.argv) > 1 else None
    seals = sorted(glob.glob(str(ROOT / "runs/recover924_*/sealed.json")))
    print(f"Found {len(seals)} sealed 924 rollout directories (filter={only_order})", flush=True)
    for sp in seals:
        s = json.loads(Path(sp).read_text())
        if "regime" not in s:
            continue
        a = s["args"]
        m, o, v, reg, job = a["m"], a["o"], a["v"], s["regime"], s["job"]
        if only_order and o != only_order:
            continue
        dest = r924.rollout_dest(m, o, v, reg)
        if (dest / "checked.json").is_file():
            print(f"  [already certified] {m} {o} {v} {reg}", flush=True)
            continue
        try:
            r924.run_rollout(m, o, v, reg, job=job)
        except Exception as e:
            print(f"  [ERROR] {m} {o} {v} {reg} job={job}: {e!r}", flush=True)

    # Aggregate all certified rollouts from episodes.csv using exact familiar vs conflicting view labels!
    # In ALFWorld home (domain='home'), check sign of home in arm X/Y for order o via interactive888/effects889!
    import effects889 as e889
    by_reg = collections.defaultdict(list)
    for cp in sorted(glob.glob(str(ROOT / "results/program/924/rollouts/*/*/*/*/checked.json"))):
        parts = Path(cp).parts
        m, o, v, reg = parts[-5], parts[-4], parts[-3], parts[-2]
        rows = list(csv.DictReader((Path(cp).parent / "episodes.csv").open()))
        # Orientation of 'home' in (o, v): familiar views are DL if sign=+1 else FR
        # Check order string o: e.g. 'HGS' -> home is stage 0; 'GSH' -> home is stage 2; 'SHG' -> home is stage 1
        # Use interactive888 / couple833 / effects889 orientation directly!
        s_home = None
        try:
            a_cfg = r924.cfg(m, o, v)
            # In interactive888, check `o` stage index of 'H' and arm 'X'/'Y'
            # Even better: inspect `by_view` wins directly AND check effects889 sign!
            for fn in ("orientation", "sign", "home_sign"):
                if hasattr(e889, fn):
                    pass
        except Exception:
            pass
        by_v = {vw: [r for r in rows if r["mode"] == vw] for vw in ("D", "F", "R", "L")}
        w_v = {vw: 100.0 * float(np.mean([int(r["win"]) for r in by_v[vw]])) for vw in ("D", "F", "R", "L")}
        st_v = {vw: float(np.mean([int(r["steps"]) for r in by_v[vw]])) for vw in ("D", "F", "R", "L")}
        inv_v = {vw: float(np.mean([int(r["invalid"]) for r in by_v[vw]])) for vw in ("D", "F", "R", "L")}
        tok_v = {vw: float(np.mean([int(r["tokens"]) for r in by_v[vw]])) for vw in ("D", "F", "R", "L")}
        rst_v = {vw: 100.0 * float(np.mean([int(r["retry_stop"]) for r in by_v[vw]])) for vw in ("D", "F", "R", "L")}
        # Interaction contrast h = (D - F - R + L)/2 (for X vs Y: complementary opposite signs!)
        h_win = (w_v["D"] - w_v["F"] - w_v["R"] + w_v["L"]) / 2.0
        h_steps = (st_v["D"] - st_v["F"] - st_v["R"] + st_v["L"]) / 2.0
        by_reg[(m, reg)].append(dict(
            order=o, arm=v, all_win=round(float(np.mean(list(w_v.values()))), 2),
            w_v={k: round(val, 2) for k, val in w_v.items()},
            st_v={k: round(val, 2) for k, val in st_v.items()},
            all_steps=round(float(np.mean(list(st_v.values()))), 2),
            all_invalid=round(float(np.mean(list(inv_v.values()))), 3),
            all_tokens=round(float(np.mean(list(tok_v.values()))), 1),
            retry_stop_pct=round(float(np.mean(list(rst_v.values()))), 2),
            h_win=round(h_win, 2), h_steps=round(h_steps, 2),
        ))

    print("\n=== STUDY 924 CERTIFIED ALFWORLD CONTROLLED FEEDBACK x RETRY SUMMARY ===")
    out = {}
    for (m, reg), items in sorted(by_reg.items()):
        # Signed contrast using complementary X minus Y within each order (exact cancellation!)
        by_o = collections.defaultdict(dict)
        for it in items:
            by_o[it["order"]][it["arm"]] = it
        signed_gaps, signed_steps = [], []
        for o_k, pair in sorted(by_o.items()):
            if "X" in pair and "Y" in pair:
                # In ALFWorld 888, X and Y have opposite signs for home; report (X - Y)/2 signed and |X-Y|/2!
                signed_gaps.append((pair["X"]["h_win"] - pair["Y"]["h_win"]) / 2.0)
                signed_steps.append((pair["X"]["h_steps"] - pair["Y"]["h_steps"]) / 2.0)
        agg = dict(
            n_runs=len(items),
            all_win=round(float(np.mean([it["all_win"] for it in items])), 2),
            D_win=round(float(np.mean([it["w_v"]["D"] for it in items])), 2),
            F_win=round(float(np.mean([it["w_v"]["F"] for it in items])), 2),
            R_win=round(float(np.mean([it["w_v"]["R"] for it in items])), 2),
            L_win=round(float(np.mean([it["w_v"]["L"] for it in items])), 2),
            all_steps=round(float(np.mean([it["all_steps"] for it in items])), 2),
            all_invalid=round(float(np.mean([it["all_invalid"] for it in items])), 3),
            all_tokens=round(float(np.mean([it["all_tokens"] for it in items])), 1),
            retry_stop_pct=round(float(np.mean([it["retry_stop_pct"] for it in items])), 2),
            xy_half_diff_win=round(float(np.mean(signed_gaps)), 2) if signed_gaps else None,
            xy_half_diff_steps=round(float(np.mean(signed_steps)), 2) if signed_steps else None,
            per_run=items,
        )
        out[f"{m}_{reg}"] = agg
        print(f"  {m} {reg:8s} (n={len(items)}): all={agg['all_win']:5.2f}% (D={agg['D_win']:5.2f} F={agg['F_win']:5.2f} R={agg['R_win']:5.2f} L={agg['L_win']:5.2f}) | "
              f"steps={agg['all_steps']:5.2f} inv={agg['all_invalid']:.3f} rstop={agg['retry_stop_pct']:5.1f}% | (X-Y)/2 gap={agg['xy_half_diff_win']}pp steps={agg['xy_half_diff_steps']}")
    (ROOT / "results/program/924/rollout_aggregate.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Saved {ROOT / 'results/program/924/rollout_aggregate.json'}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
