"""Study 933: Replay Policy Under Limited Budget (10%, 20%, 50% targeted balanced-replay allocation).
Uses exact paired counterfactual savings from certified Study 925b (r=0.00 balanced vs r=1.00 biased)
on the 36 paired STE tools to compare random allocation, starting margin, archive prior magnitude,
retrieval-hit heuristic, and oracle upper bound on saved conflicting failures and worst-display utility.
"""
import collections, csv, glob, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import calibrate916 as cal916
import probe916 as p916
import grade712 as syntax
from couple833 import hx, design, VIEWS

OUT = ROOT / "results/program/933"


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evaluate_model(m):
    # Find all certified (seed, arm) pairs having BOTH r=0.00 and r=1.00 in results/program/925b/m/
    pairs = []
    for p1 in sorted(glob.glob(str(ROOT / "results/program/925b" / m / "*" / "*" / "1.00" / "checked.json"))):
        c1 = json.loads(Path(p1).read_text())
        parts = Path(p1).parts
        seed, arm = parts[-4], parts[-3]
        p0 = ROOT / "results/program/925b" / m / seed / arm / "0.00" / "checked.json"
        if not p0.is_file():
            continue
        c0 = json.loads(p0.read_text())
        r0 = ROOT / "runs" / f"dose925_{m}_{seed}_{arm}_0.00_{c0['gpu']}"
        r1 = ROOT / "runs" / f"dose925_{m}_{seed}_{arm}_1.00_{c1['gpu']}"
        pairs.append((seed, arm, r0, r1))
    if not pairs:
        return None

    names = p916.src.menus.src.old.state(3)[0]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    truth_map = syntax.tape()
    keys = sorted(truth_map)
    y_true = np.array([name_to_idx[truth_map[k]["action"]] for k in keys], dtype=np.int64)
    v_signs = np.array([1, -1, -1, 1])

    budgets = (0.10, 0.20, 0.50)
    methods = ("random", "low_margin_0", "abs_arch_prior_1", "conf_margin_1", "signed_offset_1", "oracle_savings")
    agg = collections.defaultdict(list)

    for seed, arm, r0, r1 in pairs:
        z0 = np.load(r0 / "logp.npz")
        z1 = np.load(r1 / "logp.npz")
        dev0, ar0 = z0["dev"].astype(np.float64), z0["arch"].astype(np.float64)
        dev1, ar1 = z1["dev"].astype(np.float64), z1["arch"].astype(np.float64)

        policies = design.assignments(arm)
        api_signs = np.array([policies[hx(nm)]["sign"] if hx(nm) in policies else 0 for nm in names], dtype=int)
        paired_tools = np.where(api_signs != 0)[0]
        assert len(paired_tools) == 36

        # Archive offsets (zero-label monitor on the biased checkpoint r=1.00!)
        u1 = np.stack([cal916.fit_prior(ar1[:, vi, :])[0] for vi in range(4)], axis=0)  # (4, 50)
        u1_int = (-u1 * v_signs[:, None]).mean(axis=0)  # interaction offset per tool!

        # Tool-level exact counterfactual savings (both trie-selection and free greedy exact call!)
        raw0 = json.loads((r0 / "calls.json").read_text())
        raw1 = json.loads((r1 / "calls.json").read_text())
        j0 = np.zeros((800, 4))
        j1 = np.zeros((800, 4))
        for i, k in enumerate(keys):
            for vi, vw in enumerate(VIEWS):
                j0[i, vi] = syntax.check(raw0["proposals"][raw0["routes"][k][vw]], truth_map[k])[1]["joint"]
                j1[i, vi] = syntax.check(raw1["proposals"][raw1["routes"][k][vw]], truth_map[k])[1]["joint"]
        t0 = (dev0.argmax(-1) == y_true[:, None]).astype(float)
        t1 = (dev1.argmax(-1) == y_true[:, None]).astype(float)

        # Per-tool features and ground-truth counterfactual savings when switching tool c from r=1.00 -> r=0.00!
        # Conflicting displays for tool c: views where api_signs[c] * v_signs[vi] < 0
        sav_trie_conf, sav_trie_all, sav_joint_conf, sav_joint_all = {}, {}, {}, {}
        feat_margin0, feat_abs_u1, feat_signed_u1, feat_conf_margin1 = {}, {}, {}, {}
        for c in paired_tools:
            rows = np.where(y_true == c)[0]
            conf_vi = [vi for vi in range(4) if api_signs[c] * v_signs[vi] < 0]
            sav_trie_conf[c] = float(t0[rows][:, conf_vi].mean() - t1[rows][:, conf_vi].mean())
            sav_trie_all[c] = float(t0[rows].mean() - t1[rows].mean())
            sav_joint_conf[c] = float(j0[rows][:, conf_vi].mean() - j1[rows][:, conf_vi].mean())
            sav_joint_all[c] = float(j0[rows].mean() - j1[rows].mean())

            # Starting margin on archive / unbiased model (r=0.00): true logit minus best rival logit
            lp0_c = dev0[rows].mean(axis=1)  # (n_c, 50)
            rivals0 = np.delete(lp0_c, c, axis=1).max(axis=1)
            feat_margin0[c] = -float((lp0_c[:, c] - rivals0).mean())  # higher = LOWER margin = higher risk!

            # Zero-label archive monitor on biased checkpoint: |u1_int[c]| and signed u1_int[c]*s_c
            feat_abs_u1[c] = abs(float(u1_int[c]))
            feat_signed_u1[c] = float(u1_int[c] * api_signs[c])

            # Archive-only unlabeled top1-top2 margin of predictions assigned to tool c under conflicting views
            # (fully unsupervised diagnostic on ar1!)
            ar_c = ar1[:, conf_vi, :]  # (100, 2, 50)
            # Proxy: mean relative deficit of tool c in conflicting views vs familiar views on unlabeled archive
            fam_vi = [vi for vi in range(4) if api_signs[c] * v_signs[vi] > 0]
            feat_conf_margin1[c] = float(ar1[:, fam_vi, c].mean() - ar1[:, conf_vi, c].mean())

        rng = np.random.default_rng(int(seed) + (1 if arm == "X1" else 2))
        for b in budgets:
            k_sel = max(1, int(round(b * len(paired_tools))))
            # Compute random baseline across 200 draws
            r_tc, r_ta, r_jc, r_ja = [], [], [], []
            for _ in range(200):
                ch = rng.choice(paired_tools, size=k_sel, replace=False)
                r_tc.append(100.0 * sum(sav_trie_conf[c] for c in ch) / len(paired_tools))
                r_ta.append(100.0 * sum(sav_trie_all[c] for c in ch) / len(paired_tools))
                r_jc.append(100.0 * sum(sav_joint_conf[c] for c in ch) / len(paired_tools))
                r_ja.append(100.0 * sum(sav_joint_all[c] for c in ch) / len(paired_tools))
            agg[("random", b)].append((float(np.mean(r_tc)), float(np.mean(r_ta)), float(np.mean(r_jc)), float(np.mean(r_ja))))

            for m_nm, fmap in (
                ("low_margin_0", feat_margin0),
                ("abs_arch_prior_1", feat_abs_u1),
                ("signed_offset_1", feat_signed_u1),
                ("conf_margin_1", feat_conf_margin1),
                ("oracle_savings", sav_trie_conf),
            ):
                ch = sorted(paired_tools, key=lambda c: -fmap[c])[:k_sel]
                agg[(m_nm, b)].append((
                    100.0 * sum(sav_trie_conf[c] for c in ch) / len(paired_tools),
                    100.0 * sum(sav_trie_all[c] for c in ch) / len(paired_tools),
                    100.0 * sum(sav_joint_conf[c] for c in ch) / len(paired_tools),
                    100.0 * sum(sav_joint_all[c] for c in ch) / len(paired_tools),
                ))

    rows_out = []
    print(f"\n=== STUDY 933 ({m}, n={len(pairs)} paired runs): TARGETED BALANCED-REPLAY BUDGET ALLOCATION ===")
    print(f"{'Budget':>6s} {'Method':18s} | {'Trie Conf Saved':>15s} {'Trie All Saved':>14s} | {'Joint Conf Saved':>16s} {'Joint All Saved':>15s}")
    for b in budgets:
        for m_nm in methods:
            arr = np.array(agg[(m_nm, b)])
            tc, ta, jc, ja = arr.mean(axis=0)
            row = dict(model=m, n_runs=len(pairs), budget=b, method=m_nm,
                       trie_conf_saved_pp=round(float(tc), 2), trie_all_saved_pp=round(float(ta), 2),
                       joint_conf_saved_pp=round(float(jc), 2), joint_all_saved_pp=round(float(ja), 2))
            rows_out.append(row)
            print(f"{int(b*100):5d}% {m_nm:18s} | {tc:+14.2f}pp {ta:+13.2f}pp | {jc:+15.2f}pp {ja:+14.2f}pp")
    return rows_out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for m in ("olmo1", "olmo7"):
        r = evaluate_model(m)
        if r:
            all_rows.extend(r)
    if all_rows:
        p_csv = OUT / "policy_budget.csv"
        with p_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        (OUT / "checked.json").write_text(json.dumps(dict(
            csv=sha_file(p_csv), code=sha_file(Path(__file__)), n_rows=len(all_rows),
        ), indent=2, sort_keys=True) + "\n")
        print(f"\nSaved {p_csv} & checked.json")


if __name__ == "__main__":
    main()
