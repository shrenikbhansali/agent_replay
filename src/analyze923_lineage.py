"""Study 923-Analysis: Parent-adjusted lineage contrasts (10,000-draw paired tool bootstrap)
AND Paired Relative Drift Graph Estimator (Study 926/934) tested directly on REAL PUBLIC
RELEASED parent->child model lineages (OLMo-2 7B SFT->DPO->RLVR, OLMo-2 13B SFT->DPO->RLVR,
Zephyr-7B SFT->DPO, and OLMo-2 1B SFT->DPO->RLVR when certified).
"""
import collections, csv, glob, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import calibrate916 as cal916
import lineage923 as l923

OUT = ROOT / "results/program/923"
IFACES = ("orig", "rev", "alias", "fmt", "ex_orig", "ex_rev")


def load_model_logp(model_tag):
    """Load certified 923 logp.npz and metrics.csv for a model."""
    cpath = OUT / model_tag / "checked.json"
    if not cpath.is_file():
        return None
    chk = json.loads(cpath.read_text())
    rdir = ROOT / "runs" / f"lineage923_{model_tag}_{chk['gpu']}"
    z = np.load(rdir / "logp.npz")
    rows = {r["iface"]: r for r in csv.DictReader((OUT / model_tag / "metrics.csv").open())}
    return dict(chk=chk, z=z, rows=rows)


def paired_graph_estimate(L_child, L_parent, L_child_ref, L_parent_ref, obs_rows, top_k=8, lam=1e-2):
    """Codex's Paired Relative Drift Graph Estimator on real public (child vs parent) lineages:
      [l_{1,v}(k,j) - l_{1,ref}(k,j)] - [l_{0,v}(k,j) - l_{0,ref}(k,j)] ~ b_k - b_j
    Uses only `obs_rows` (archive rows with observed coverage, e.g. 50% or 75% of tools) and top-K
    competitors per row to infer relative drift b for ALL tools connected by competitor edges!
    Returns offset u = -b (subtract relative drift, zero-mean per connected component).
    """
    n, c = L_child.shape
    # Restrict to the 32 tool columns (exclude abstain column 32 if present)
    C = min(c, 32)
    lc_v = L_child[obs_rows, :C].astype(np.float64)
    lp_v = L_parent[obs_rows, :C].astype(np.float64)
    lc_r = L_child_ref[obs_rows, :C].astype(np.float64)
    lp_r = L_parent_ref[obs_rows, :C].astype(np.float64)

    # Double-difference matrix D[i, k] = (lc_v - lc_r) - (lp_v - lp_r)
    D = (lc_v - lc_r) - (lp_v - lp_r)
    # Build top-K competitor edges per observed archive query using child scores
    A = np.zeros((C, C), dtype=np.float64)
    rhs = np.zeros(C, dtype=np.float64)
    adj = collections.defaultdict(set)
    for i in range(len(obs_rows)):
        top = np.argsort(-lc_v[i])[:top_k]
        # Connect top competitor (anchor) to all others in top-K, plus pairwise in top-4
        for a_i in range(len(top)):
            for b_i in range(a_i + 1, len(top)):
                k, j = int(top[a_i]), int(top[b_i])
                w = 1.0 / max(a_i + b_i, 1)
                diff = D[i, k] - D[i, j]
                A[k, k] += w
                A[j, j] += w
                A[k, j] -= w
                A[j, k] -= w
                rhs[k] += w * diff
                rhs[j] -= w * diff
                adj[k].add(j)
                adj[j].add(k)

    # Connected components & regularized Laplacian solve (zero-mean per component, 0 for isolated)
    seen = set()
    b = np.zeros(C, dtype=np.float64)
    n_conn = 0
    for node in range(C):
        if node in seen or not adj[node]:
            continue
        comp = []
        q = [node]
        seen.add(node)
        while q:
            u = q.pop()
            comp.append(u)
            for nb in adj[u]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        if len(comp) < 2:
            continue
        n_conn += len(comp)
        idx = np.array(comp, dtype=np.int64)
        SubA = A[np.ix_(idx, idx)] + lam * np.eye(len(idx))
        SubR = rhs[idx]
        # Zero-sum constraint on component
        M = np.zeros((len(idx) + 1, len(idx) + 1))
        M[:len(idx), :len(idx)] = SubA
        M[:len(idx), len(idx)] = 1.0
        M[len(idx), :len(idx)] = 1.0
        r_vec = np.zeros(len(idx) + 1)
        r_vec[:len(idx)] = SubR
        sol = np.linalg.solve(M, r_vec)[:len(idx)]
        sol -= sol.mean()
        b[idx] = sol
    return -b, n_conn


def main():
    bench = l923.build_benchmark()
    tools = bench["tools"]
    tool_idx = {nm: i for i, nm in enumerate(tools)}
    y_eval = np.array([tool_idx[x["name"]] for x in bench["core_eval"]], dtype=np.int64)
    y_arch = np.array([tool_idx[x["name"]] for x in bench["archive"]], dtype=np.int64)
    assert len(y_eval) == 192 and len(y_arch) == 64

    # 1) Parent-adjusted lineage contrasts with 10,000-draw paired tool bootstrap
    pairs = [
        ("olmo7s", "olmo7d", "OLMo-2-7B: SFT -> DPO"),
        ("olmo7d", "olmo7",  "OLMo-2-7B: DPO -> RLVR"),
        ("olmo7s", "olmo7",  "OLMo-2-7B: SFT -> RLVR"),
        ("olmo13s", "olmo13d", "OLMo-2-13B: SFT -> DPO"),
        ("olmo13d", "olmo13",  "OLMo-2-13B: DPO -> RLVR"),
        ("olmo13s", "olmo13",  "OLMo-2-13B: SFT -> RLVR"),
        ("zs", "zd", "Zephyr-7B: SFT -> DPO"),
        ("olmo1s", "olmo1d", "OLMo-2-1B: SFT -> DPO"),
        ("olmo1d", "olmo1",  "OLMo-2-1B: DPO -> RLVR"),
    ]

    loaded = {}
    for m in sorted({p for ab in pairs for p in ab[:2]}):
        d = load_model_logp(m)
        if d is not None:
            loaded[m] = d

    print(f"Loaded {len(loaded)} certified public checkpoints: {sorted(loaded)}")

    # Group eval indices by tool (32 tools x 6 items each)
    by_tool = np.array([np.where(y_eval == c)[0] for c in range(32)], dtype=np.int64)
    rng = np.random.default_rng(92301)
    W = rng.multinomial(32, [1 / 32.0] * 32, size=10000) / 32.0  # (10000, 32)

    lineage_rows = []
    print("\n=== PARENT-ADJUSTED PUBLIC LINEAGE CONTRASTS: (V_child,orig - V_child,pert) - (V_par,orig - V_par,pert) ===")
    for par, ch, label in pairs:
        if par not in loaded or ch not in loaded:
            continue
        zp, zc = loaded[par]["z"], loaded[ch]["z"]
        for pert in ("rev", "alias", "fmt", "ex_orig"):
            # Raw 32-way trie selection accuracy
            p_orig = (zp["orig"][:192, :32].argmax(1) == y_eval).astype(float)
            p_pert = (zp[pert][:192, :32].argmax(1) == y_eval).astype(float)
            c_orig = (zc["orig"][:192, :32].argmax(1) == y_eval).astype(float)
            c_pert = (zc[pert][:192, :32].argmax(1) == y_eval).astype(float)

            # Parent-adjusted excess sensitivity (positive = child is MORE hurt by `pert` than parent!)
            par_drop = 100.0 * (p_orig - p_pert)[by_tool].mean(1)
            ch_drop = 100.0 * (c_orig - c_pert)[by_tool].mean(1)
            excess = ch_drop - par_drop
            ci = np.percentile(W @ excess, [2.5, 97.5])

            # Same AFTER zero-retraining Arch-PMD calibration!
            def arch_ok(z_m, ifc):
                u, _ = cal916.fit_prior(z_m[ifc][224:288, :32])
                return ((z_m[ifc][:192, :32] + u[None, :]).argmax(1) == y_eval).astype(float)

            pa_drop = 100.0 * (arch_ok(zp, "orig") - arch_ok(zp, pert))[by_tool].mean(1)
            ca_drop = 100.0 * (arch_ok(zc, "orig") - arch_ok(zc, pert))[by_tool].mean(1)
            ex_arch = ca_drop - pa_drop
            ci_a = np.percentile(W @ ex_arch, [2.5, 97.5])

            row = dict(
                lineage=label, parent=par, child=ch, pert=pert,
                parent_drop_raw=round(float(par_drop.mean()), 2),
                child_drop_raw=round(float(ch_drop.mean()), 2),
                excess_raw=round(float(excess.mean()), 2),
                excess_raw_ci=[round(float(ci[0]), 2), round(float(ci[1]), 2)],
                excess_arch=round(float(ex_arch.mean()), 2),
                excess_arch_ci=[round(float(ci_a[0]), 2), round(float(ci_a[1]), 2)],
            )
            lineage_rows.append(row)
            if pert in ("rev", "alias", "fmt"):
                print(f"  {label:24s} {pert:6s} | par={row['parent_drop_raw']:+6.2f} ch={row['child_drop_raw']:+6.2f} | "
                      f"EXCESS={row['excess_raw']:+6.2f} [{ci[0]:+6.2f}, {ci[1]:+6.2f}] | "
                      f"after Arch-PMD={row['excess_arch']:+6.2f} [{ci_a[0]:+6.2f}, {ci_a[1]:+6.2f}]")

    # 2) Paired Relative Drift Graph Estimator directly on REAL PUBLIC LINEAGES under 50% & 75% archive coverage!
    # Scenario: child checkpoint evaluated on `rev` (perturbed interface) with reference interface `orig`,
    # when only 50% (16/32 tools) or 75% (24/32 tools) of tools exist in the archive!
    print("\n=== PAIRED RELATIVE DRIFT GRAPH ESTIMATOR ON REAL PUBLIC LINEAGES (orig->rev shift, 50% & 75% Archive Coverage!) ===")
    graph_rows = []
    for par, ch, label in pairs:
        if par not in loaded or ch not in loaded:
            continue
        zp, zc = loaded[par]["z"], loaded[ch]["z"]
        eval_c_rev = zc["rev"][:192, :32].astype(np.float64)
        ar_c_rev = zc["rev"][224:288, :32].astype(np.float64)
        ar_p_rev = zp["rev"][224:288, :32].astype(np.float64)
        ar_c_orig = zc["orig"][224:288, :32].astype(np.float64)
        ar_p_orig = zp["orig"][224:288, :32].astype(np.float64)

        raw_acc = 100.0 * float((eval_c_rev.argmax(1) == y_eval).mean())
        u_full, _ = cal916.fit_prior(ar_c_rev)
        full_arch_acc = 100.0 * float(((eval_c_rev + u_full[None, :]).argmax(1) == y_eval).mean())

        for cov_frac in (0.50, 0.75):
            n_keep = int(round(32 * cov_frac))
            acc_part_pmd, acc_graph, acc_graph_plus_par, conn_list = [], [], [], []
            rng_c = np.random.default_rng(92350 + int(cov_frac * 100))
            for rep in range(10):
                kept_tools = set(rng_c.choice(32, size=n_keep, replace=False).tolist())
                obs_rows = np.array([i for i, yt in enumerate(y_arch) if int(yt) in kept_tools], dtype=np.int64)
                # Partial-support Arch-PMD (only adjusts kept_tools, zero for unseen tools)
                kept_arr = np.array(sorted(kept_tools), dtype=np.int64)
                u_sub, _ = cal916.fit_prior(ar_c_rev[np.ix_(obs_rows, kept_arr)])
                u_part = np.zeros(32, dtype=np.float64)
                u_part[kept_arr] = u_sub
                acc_part_pmd.append(100.0 * float(((eval_c_rev + u_part[None, :]).argmax(1) == y_eval).mean()))

                # Paired Relative Drift Graph Estimator (child vs parent across orig->rev)
                u_gr, n_conn = paired_graph_estimate(ar_c_rev, ar_p_rev, ar_c_orig, ar_p_orig, obs_rows, top_k=8, lam=1e-2)
                acc_graph.append(100.0 * float(((eval_c_rev + u_gr[None, :]).argmax(1) == y_eval).mean()))
                # Also: Parent's old full Arch-PMD (from before update!) + Paired Relative Drift Graph update!
                u_par_old, _ = cal916.fit_prior(ar_p_rev)
                acc_graph_plus_par.append(100.0 * float(((eval_c_rev + u_par_old[None, :] + u_gr[None, :]).argmax(1) == y_eval).mean()))
                conn_list.append(n_conn)

            gr_row = dict(
                lineage=label, parent=par, child=ch, coverage=cov_frac,
                raw=round(raw_acc, 2), full_arch_pmd=round(full_arch_acc, 2),
                partial_arch_pmd=round(float(np.mean(acc_part_pmd)), 2),
                paired_graph_only=round(float(np.mean(acc_graph)), 2),
                parent_pmd_plus_graph=round(float(np.mean(acc_graph_plus_par)), 2),
                mean_connected=round(float(np.mean(conn_list)), 1),
            )
            graph_rows.append(gr_row)
            print(f"  {label:24s} cov={int(cov_frac*100)}% | raw={gr_row['raw']:5.2f} part_PMD={gr_row['partial_arch_pmd']:5.2f} "
                  f"graph={gr_row['paired_graph_only']:5.2f} parPMD+graph={gr_row['parent_pmd_plus_graph']:5.2f} "
                  f"(full_PMD={gr_row['full_arch_pmd']:5.2f}, conn={gr_row['mean_connected']}/32)")

    (OUT / "lineage_summary.json").write_text(json.dumps(dict(
        models=sorted(loaded), lineage_contrasts=lineage_rows, paired_graph_public=graph_rows,
    ), indent=2, sort_keys=True) + "\n")
    print(f"\nSaved {OUT / 'lineage_summary.json'}")


if __name__ == "__main__":
    main()
