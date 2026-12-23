"""Studies 925a & 926a (CPU):
- 925a: 847 signed/abs/RMS/max spillover + sham audit; 914 5-fold additive margin certification & hard-negative discrimination.
- 926a: 11-method incomplete-archive, label-shift (BBSE/EM), true batch centering, L2-swept archive CE, and paired-graph relative drift benchmark.
"""
import sqlite3
import csv, hashlib, json, math, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import decode916 as d916
import calibrate916 as cal916

OUT925 = ROOT / "results/program/925a"
OUT926 = ROOT / "results/program/926a"
ARMS = d916.ARMS
VIEWS = d916.VIEWS


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def fit_ce_l2(mat, y, lam):
    """Strictly convex intercept-only CE on log-score matrix (n, c) with sum(u)=0 and L2 penalty lam/2 * ||u||^2.
    At lam=0 on a balanced archive (each class appears n/c times), grad = sum_i p_i - t, IDENTICAL to Arch-PMD!
    """
    x = np.asarray(mat, dtype=np.float64)
    n, c = x.shape
    counts = np.bincount(y, minlength=c).astype(np.float64)
    u = np.zeros(c, dtype=np.float64)
    eye = np.eye(c)

    def eval_fn(v):
        z = x + v[None, :]
        m = z.max(axis=1, keepdims=True)
        e = np.exp(z - m)
        s = e.sum(axis=1, keepdims=True)
        p = e / s
        f = float(np.sum(m[:, 0] + np.log(s[:, 0]) - z[np.arange(n), y]) + 0.5 * lam * n * np.dot(v, v))
        g = p.sum(axis=0) - counts + lam * n * v
        return f, g, p

    f, g, p = eval_fn(u)
    for _ in range(120):
        if np.max(np.abs(g)) / max(n, 1) < 1e-10:
            break
        H = np.diag(p.sum(axis=0)) - p.T @ p + (lam * n + max(1e-10, 1e-8 * float(np.max(np.abs(g))))) * eye
        A = np.zeros((c + 1, c + 1))
        A[:c, :c] = H
        A[:c, c] = 1.0
        A[c, :c] = 1.0
        rhs = np.zeros(c + 1)
        rhs[:c] = -g
        d = np.linalg.solve(A, rhs)[:c]
        d -= d.mean()
        slope = float(np.dot(g, d))
        if slope >= 0:
            d = -g
            d -= d.mean()
            slope = float(np.dot(g, d))
        step = 1.0
        while step > 1e-12:
            un = u + step * d
            un -= un.mean()
            fn, gn, pn = eval_fn(un)
            if fn <= f + 1e-4 * step * slope:
                u, f, g, p = un, fn, gn, pn
                break
            step *= 0.5
        else:
            break
    u -= u.mean()
    return u


def fit_pmd_partial(mat, present_classes, c_total):
    """Archive PMD when only a subset `present_classes` of tools appear in the archive.
    Matches uniform marginal over present_classes on archive queries; unsupported classes shrink to offset 0!
    """
    present = sorted(set(int(k) for k in present_classes))
    if len(present) == c_total:
        u, _ = cal916.fit_prior(mat)
        return u
    if len(present) <= 1 or len(mat) == 0:
        return np.zeros(c_total, dtype=np.float64)
    # Solve marginal matching restricted to present columns, anchor mean=0 so unsupported tools receive 0 shift
    sub = np.asarray(mat, dtype=np.float64)[:, present]
    u_sub, _ = cal916.fit_prior(sub)
    u = np.zeros(c_total, dtype=np.float64)
    u[present] = u_sub
    return u


def fit_em_label_shift(test_logp, arch_logp, max_iter=60):
    """Prior-aware Saerens-style EM label-shift calibration:
    1) Calibrate model on balanced archive -> u_arch (removes display bias under uniform prior pi_0 = 1/c).
    2) Estimate target prior pi_hat on test stream via EM on calibrated probabilities p_0(y|x).
    3) Adjust log-scores by u_arch + log(pi_hat / pi_0) -> Bayes-optimal under shifted demand!
    """
    c = test_logp.shape[1]
    u_arch, _ = cal916.fit_prior(arch_logp)
    p0 = softmax(test_logp + u_arch[None, :])
    pi = np.full(c, 1.0 / c, dtype=np.float64)
    for _ in range(max_iter):
        w = p0 * (pi[None, :] * c)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
        pi_new = np.clip(w.mean(axis=0), 1e-4 / c, 1.0)
        pi_new /= pi_new.sum()
        if np.max(np.abs(pi_new - pi)) < 1e-6:
            pi = pi_new
            break
        pi = pi_new
    u_tot = u_arch + np.log(pi * c)
    u_tot -= u_tot.mean()
    return u_tot, pi


def fit_bbse_label_shift(test_logp, arch_logp, arch_y, ridge=1e-2):
    """BBSE (Lipton+18) label-shift estimator using archive confusion matrix on top-1 calibrated predictions."""
    c = test_logp.shape[1]
    u_arch, _ = cal916.fit_prior(arch_logp)
    pred_a = (arch_logp + u_arch[None, :]).argmax(axis=1)
    # Confusion matrix C[j, k] = P_src(pred=j | true=k)
    C = np.full((c, c), 1e-3 / c, dtype=np.float64)
    for yt, yp in zip(arch_y, pred_a):
        C[yp, yt] += 1.0
    C /= C.sum(axis=0, keepdims=True)
    pred_t = (test_logp + u_arch[None, :]).argmax(axis=1)
    mu_t = np.bincount(pred_t, minlength=c).astype(np.float64) / len(pred_t)
    # Regularized solve (C^T C + ridge I) pi = C^T mu_t
    pi = np.linalg.solve(C.T @ C + ridge * np.eye(c), C.T @ mu_t)
    pi = np.clip(pi, 1e-3 / c, 1.0)
    pi /= pi.sum()
    u_tot = u_arch + np.log(pi * c)
    u_tot -= u_tot.mean()
    return u_tot, pi, float(np.linalg.cond(C))


def fit_paired_graph_drift(l1_v, l1_ref, l0_v, l0_ref, shortlist_k=8, lam=1.0, active_mask=None):
    """Codex §926 candidate method: Paired relative drift graph estimator.
    Given current model (l1) and reference/parent model (l0) scored on the SAME historical requests
    under target display v and reference display ref, fit:
        [l1_v(k,j) - l1_ref(k,j)] - [l0_v(k,j) - l0_ref(k,j)] ~= b_k - b_j
    over top-shortlist_k candidate edges per query via support-weighted ridge least squares,
    zero-mean per connected component, shrinking unsupported nodes to 0.
    Returns -b (offset to ADD to l1_v to remove relative drift!).
    """
    n, c = l1_v.shape
    # If l0 is None, fall back to current-model-only relative display contrast
    if l0_v is None:
        delta = l1_v - l1_ref
    else:
        delta = (l1_v - l1_ref) - (l0_v - l0_ref)
    L = np.zeros((c, c), dtype=np.float64)
    rhs = np.zeros(c, dtype=np.float64)
    edge_cnt = np.zeros((c, c), dtype=np.float64)
    for i in range(n):
        if active_mask is not None and not active_mask[i]:
            continue
        # Candidate shortlist from reference model/view (top-k plausible tools, avoids -78 nat garbage!)
        base_score = l0_ref[i] if l0_ref is not None else l1_ref[i]
        cand = np.argsort(base_score)[-shortlist_k:]
        # Weight edges by softmax confidence on shortlist so boundary competitors dominate
        w_node = softmax(base_score[cand])
        for a_i in range(len(cand)):
            for b_i in range(a_i + 1, len(cand)):
                k, j = int(cand[a_i]), int(cand[b_i])
                w = float(w_node[a_i] + w_node[b_i])
                obs = float(delta[i, k] - delta[i, j])
                L[k, k] += w
                L[j, j] += w
                L[k, j] -= w
                L[j, k] -= w
                rhs[k] += w * obs
                rhs[j] -= w * obs
                edge_cnt[k, j] += 1
                edge_cnt[j, k] += 1
    # Connected components & regularized solve per component
    visited = np.zeros(c, dtype=bool)
    b = np.zeros(c, dtype=np.float64)
    n_comp = 0
    covered_nodes = 0
    for start in range(c):
        if visited[start] or L[start, start] <= 0:
            continue
        comp = []
        q = [start]
        visited[start] = True
        while q:
            u = q.pop()
            comp.append(u)
            for nb in np.where(edge_cnt[u] > 0)[0]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(int(nb))
        n_comp += 1
        covered_nodes += len(comp)
        idx = np.array(comp, dtype=int)
        Lc = L[np.ix_(idx, idx)] + lam * np.eye(len(idx))
        rc = rhs[idx]
        bc = np.linalg.solve(Lc, rc)
        bc -= bc.mean()
        b[idx] = bc
    return -b, dict(n_comp=n_comp, covered_nodes=covered_nodes, total_edges=int(edge_cnt.sum() // 2))


def run_925a():
    """925a: 847 spillover/sham matrix audit + 914 5-fold additive margin certification & hard-negative discrimination."""
    OUT925.mkdir(parents=True, exist_ok=True)
    res = dict(spillover847={}, additive914={})

    # Part 1: 847 spillover + sham check
    for m in ("olmo7", "olmo1"):
        p847 = ROOT / "results/program/847" / m
        # Check exact files available
        ef_rows = list(csv.DictReader((p847 / "effects.csv").open()))
        sh_rows = list(csv.DictReader((p847 / "shams.csv").open())) if (p847 / "shams.csv").exists() else []
        mat_path = p847 / "matrix.csv"
        m_info = dict(shams=sh_rows)
        if mat_path.exists():
            mrows = list(csv.DictReader(mat_path.open()))
            # Inspect columns & compute signed, abs, rms, per-source max for off-diagonal joint
            cols = list(mrows[0].keys())
            m_info["matrix_cols"] = cols
            m_info["n_matrix_rows"] = len(mrows)
            # Filter joint metric off-diagonal
            off_vals = []
            own_vals = []
            by_src = defaultdict(list)
            for r in mrows:
                if r.get("metric", "joint") != "joint":
                    continue
                if r.get("view", "all") not in ("all", "joint", ""):
                    continue
                val = float(r.get("effect", r.get("diff", r.get("value", 0.0))))
                src_api = r.get("source", r.get("src", ""))
                tgt_api = r.get("target", r.get("tgt", ""))
                if src_api == tgt_api:
                    own_vals.append(val)
                else:
                    off_vals.append(val)
                    by_src[src_api].append(abs(val))
            if off_vals:
                ov = np.array(off_vals) * 100.0
                ow = np.array(own_vals) * 100.0
                pmax = [max(v) * 100.0 for v in by_src.values() if v]
                m_info["recomputed"] = dict(
                    n_own=len(ow), own_mean=round(float(ow.mean()), 3),
                    n_off=len(ov), off_signed_mean=round(float(ov.mean()), 3),
                    off_abs_mean=round(float(np.abs(ov).mean()), 3),
                    off_rms=round(float(np.sqrt(np.mean(ov ** 2))), 3),
                    off_per_src_max_mean=round(float(np.mean(pmax)), 3),
                    off_max_abs=round(float(np.max(np.abs(ov))), 3),
                )
        m_info["effects_summary"] = [
            r for r in ef_rows
            if r.get("group") == "all" and r.get("metric") == "joint"
        ]
        res["spillover847"][m] = m_info
        print(f"[925a] 847 {m}: shams={len(sh_rows)} recomputed={m_info.get('recomputed', 'from_effects')}", flush=True)

    # Part 2: 914 5-fold additive decomposition, margin certification, & hard-negative discrimination
    csv_rows = []
    for m in ("olmo7", "olmo1"):
        for s in ("A", "O"):
            ctx = d916.load_panel_context(m, s)
            # test_logp: (7, 800, 4, 50), y_true: (800,)
            logp = ctx["test_logp"].reshape(7, 800, 4, 50).astype(np.float64)
            y_true = ctx["y_true"]
            # Center per query+display across classes
            c_logp = logp - logp.mean(axis=-1, keepdims=True)
            # 1) Hard-negative pairwise discrimination:
            # Using balanced model B (index 6) across all 4 displays, find for each tool a its top-2 and top-5
            # most confusable rival tools (highest mean logp on requests of tool a, excluding a itself).
            b_scores = logp[6].mean(axis=1)  # (800, 50)
            rivals_top2, rivals_top5 = {}, {}
            for a in range(50):
                mask_a = (y_true == a)
                mean_rival = b_scores[mask_a].mean(axis=0)
                mean_rival[a] = -1e9
                order = np.argsort(mean_rival)[::-1]
                rivals_top2[a] = order[:2].tolist()
                rivals_top5[a] = order[:5].tolist()

            # Compute exact pairwise accuracy & loss on hard negatives (top-2 and top-5 rivals) for paired fits X/Y
            # Identify familiar vs conflicting displays per (arm, tool) from 835/843 cases
            from separate915 import data as data915
            _, _, tgt15, sign15, lab15, _, _, _ = data915(m, s)
            assert np.array_equal(tgt15, y_true)
            # sign15: (7, 50) in {-1, 0, +1}; views DFRL have signs [+1, -1, -1, +1]
            v_signs = np.array([1, -1, -1, 1])

            hn_stats = {}
            for k_rival, rmap in (("top2", rivals_top2), ("top5", rivals_top5)):
                fam_acc, conf_acc, fam_m, conf_m = [], [], [], []
                for f in range(6):
                    for a in range(50):
                        if sign15[f, a] == 0:
                            continue
                        idx_a = np.where(y_true == a)[0]
                        for b in rmap[a]:
                            idx_b = np.where(y_true == b)[0]
                            for v_i in range(4):
                                # Double difference D_ab(x,y;d) = (l_xa - l_xb) - (l_ya - l_yb)
                                diff_x = logp[f, idx_a, v_i, a] - logp[f, idx_a, v_i, b]  # (16,)
                                diff_y = logp[f, idx_b, v_i, a] - logp[f, idx_b, v_i, b]  # (16,)
                                D_mat = diff_x[:, None] - diff_y[None, :]  # (16, 16)
                                acc = float((D_mat > 0).mean())
                                mar = float(D_mat.mean())
                                is_fam = (sign15[f, a] * v_signs[v_i] > 0)
                                if is_fam:
                                    fam_acc.append(acc); fam_m.append(mar)
                                else:
                                    conf_acc.append(acc); conf_m.append(mar)
                hn_stats[k_rival] = dict(
                    fam_acc=round(100.0 * float(np.mean(fam_acc)), 3),
                    conf_acc=round(100.0 * float(np.mean(conf_acc)), 3),
                    acc_gap=round(100.0 * float(np.mean(fam_acc) - np.mean(conf_acc)), 3),
                    fam_margin=round(float(np.mean(fam_m)), 3),
                    conf_margin=round(float(np.mean(conf_m)), 3),
                    margin_gap=round(float(np.mean(fam_m) - np.mean(conf_m)), 3),
                )

            # 2) 5-fold CV additive model on Delta = logp[X] - logp[Y] (3 complementary pairs: (0,1), (2,3), (4,5))
            # For each pair, fold-split the 800 queries stratified by tool (16/tool -> ~3/tool per fold)
            folds = np.zeros(800, dtype=int)
            for a in range(50):
                idx_a = np.where(y_true == a)[0]
                for pos, q_i in enumerate(idx_a):
                    folds[q_i] = pos % 5
            pair_rmse, pair_r2, cert_fracs, flip_agree, top2_cert = [], [], [], [], []
            for p_i, (fx, fy) in enumerate(((0, 1), (2, 3), (4, 5))):
                delta = c_logp[fx] - c_logp[fy]  # (800, 4, 50), already row-centered!
                # Fit display-specific class offset b_{d,k} on train folds, predict on val fold
                oof_pred = np.zeros_like(delta)
                for fold in range(5):
                    tr = (folds != fold)
                    va = (folds == fold)
                    b_dk = delta[tr].mean(axis=0)  # (4, 50)
                    oof_pred[va] = b_dk[None, :, :]
                resid = delta - oof_pred  # (800, 4, 50)
                mse = float(np.mean(resid ** 2))
                tot = float(np.mean(delta ** 2))
                pair_rmse.append(math.sqrt(mse))
                pair_r2.append(1.0 - mse / tot)
                # Predict fx's winners from fy + oof_pred! Check agreement with true fx winners
                # AND check margin certification: max_k |resid_i,k| - min_k resid_i,k < top1-top2 margin of predicted!
                pred_x = c_logp[fy] + oof_pred  # (800, 4, 50)
                true_w = c_logp[fx].argmax(axis=-1)
                pred_w = pred_x.argmax(axis=-1)
                flip_agree.append(float((true_w == pred_w).mean()))
                # Top-2 margin of pred_x
                part = np.partition(pred_x, -2, axis=-1)
                margin = part[..., -1] - part[..., -2]  # (800, 4)
                # Exact residual range on top-2 contenders vs global worst-case residual range
                resid_range = resid.max(axis=-1) - resid.min(axis=-1)  # (800, 4)
                cert_fracs.append(float((resid_range < margin).mean()))
                # Also check certified-only accuracy vs uncertified
                top2_idx = np.argsort(pred_x, axis=-1)[..., -2:]  # (800, 4, 2)
                r0 = np.take_along_axis(resid, top2_idx[..., 0:1], axis=-1)[..., 0]
                r1 = np.take_along_axis(resid, top2_idx[..., 1:2], axis=-1)[..., 0]
                top2_cert.append(float((np.abs(r1 - r0) < margin).mean()))

            p_rec = dict(
                panel=f"{m}_{s}",
                hard_neg=hn_stats,
                oof_additive_rmse=round(float(np.mean(pair_rmse)), 3),
                oof_additive_r2=round(100.0 * float(np.mean(pair_r2)), 2),
                oof_winner_agreement=round(100.0 * float(np.mean(flip_agree)), 2),
                global_margin_certified_pct=round(100.0 * float(np.mean(cert_fracs)), 2),
                top2_margin_certified_pct=round(100.0 * float(np.mean(top2_cert)), 2),
            )
            res["additive914"][f"{m}_{s}"] = p_rec
            csv_rows.append(dict(
                panel=f"{m}_{s}",
                hn2_fam=hn_stats["top2"]["fam_acc"], hn2_conf=hn_stats["top2"]["conf_acc"], hn2_gap=hn_stats["top2"]["acc_gap"],
                hn5_fam=hn_stats["top5"]["fam_acc"], hn5_conf=hn_stats["top5"]["conf_acc"], hn5_gap=hn_stats["top5"]["acc_gap"],
                oof_r2=p_rec["oof_additive_r2"], oof_rmse=p_rec["oof_additive_rmse"],
                winner_agree=p_rec["oof_winner_agreement"],
                global_cert=p_rec["global_margin_certified_pct"], top2_cert=p_rec["top2_margin_certified_pct"],
            ))
            print(f"[925a] {m}_{s}: HN-top2={hn_stats['top2']['fam_acc']:.2f}/{hn_stats['top2']['conf_acc']:.2f} "
                  f"(gap {hn_stats['top2']['acc_gap']:+.2f} pp, mar {hn_stats['top2']['fam_margin']:.2f}/{hn_stats['top2']['conf_margin']:.2f}), "
                  f"OOF R2={p_rec['oof_additive_r2']:.1f}%, winner_agree={p_rec['oof_winner_agreement']:.1f}%, "
                  f"top2_cert={p_rec['top2_margin_certified_pct']:.1f}%, global_cert={p_rec['global_margin_certified_pct']:.1f}%",
                  flush=True)

    (OUT925 / "summary.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    with (OUT925 / "additive_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    cert = dict(
        job=os.environ.get("SLURM_JOB_ID", "local"),
        code_sha=sha_file(Path(__file__)),
        files={"summary": sha_file(OUT925 / "summary.json"), "additive_audit": sha_file(OUT925 / "additive_audit.csv")},
    )
    (OUT925 / "checked.json").write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n")
    return res


def run_926a():
    """926a: Comprehensive offline calibration benchmark (L2-swept CE, true batch centering, EM/BBSE label shift,
    paired graph relative drift, incomplete-archive coverage/staleness/success-only × 4 traffic regimes).
    """
    OUT926.mkdir(parents=True, exist_ok=True)
    rows_ce = []
    rows_bench = []
    rows_graph = []

    # 1) Verify theoretical identity: balanced archive intercept-only CE(lam=0) == Arch-PMD, and sweep lam!
    for m in ("olmo7", "olmo1"):
        for s in ("A", "O"):
            ctx = d916.load_panel_context(m, s)
            test_lp = ctx["test_logp"].reshape(7, 800, 4, 50).astype(np.float64)
            arch_lp = ctx["arch_logp"].reshape(7, 100, 4, 50).astype(np.float64)
            y_test = ctx["y_true"]
            y_arch = ctx["arch_labels"]
            for lam in (0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.25, 1.0):
                diffs, accs_xy, accs_b = [], [], []
                for f in range(7):
                    for v_i in range(4):
                        u_pmd, _ = cal916.fit_prior(arch_lp[f, :, v_i, :])
                        u_ce = fit_ce_l2(arch_lp[f, :, v_i, :], y_arch, lam)
                        diffs.append(float(np.max(np.abs(u_pmd - u_ce))))
                        acc = float(((test_lp[f, :, v_i, :] + u_ce[None, :]).argmax(-1) == y_test).mean())
                        if f < 6:
                            accs_xy.append(acc)
                        else:
                            accs_b.append(acc)
                rec = dict(
                    panel=f"{m}_{s}", lam=lam,
                    max_abs_diff_vs_pmd=round(float(np.max(diffs)), 6),
                    xy_acc=round(100.0 * float(np.mean(accs_xy)), 2),
                    b_acc=round(100.0 * float(np.mean(accs_b)), 2),
                )
                rows_ce.append(rec)
                if lam in (0.0, 0.01, 0.05, 1.0):
                    print(f"[926a-CE] {m}_{s} lam={lam:<5g}: max|u_ce-u_pmd|={rec['max_abs_diff_vs_pmd']:.2e}, XY={rec['xy_acc']:.2f}%, B={rec['b_acc']:.2f}%", flush=True)

    # 2) Full 10-method × archive-coverage × demand-regime benchmark on olmo7A, olmo1A, olmo7O
    rng = np.random.default_rng(92601)
    for m, s in (("olmo7", "A"), ("olmo1", "A"), ("olmo7", "O")):
        ctx = d916.load_panel_context(m, s)
        test_lp = ctx["test_logp"].reshape(7, 800, 4, 50).astype(np.float64)
        arch_lp = ctx["arch_logp"].reshape(7, 100, 4, 50).astype(np.float64)
        blank_lp = ctx["blank_logp"].reshape(7, 3, 4, 50).astype(np.float64)
        y_test = ctx["y_true"]
        y_arch = ctx["arch_labels"]

        # Define demand regimes as sampling indices on the 800 test queries (size 800 each)
        tool_to_idx = [np.where(y_test == k)[0] for k in range(50)]
        # Uniform: all 800
        idx_unif = np.arange(800)
        # Zipfian: pi_k proportional to 1/(rank+1), 3 draws averaged -> build deterministic 2000-query stream
        perm = rng.permutation(50)
        zipf_p = np.zeros(50)
        for rank, k in enumerate(perm):
            zipf_p[k] = 1.0 / (rank + 1.0)
        zipf_p /= zipf_p.sum()
        zipf_tools = rng.choice(50, size=1600, p=zipf_p)
        idx_zipf = np.array([rng.choice(tool_to_idx[k]) for k in zipf_tools])
        # Single-cohort bursty: only first 12 tools (stage 0!)
        idx_burst = np.where(y_test < 12)[0]
        # Half-tools skewed (25 active tools, uneven weights)
        half_tools = sorted(rng.choice(50, size=25, replace=False).tolist())
        half_w = rng.dirichlet(np.ones(25) * 0.7)
        h_picks = rng.choice(half_tools, size=1200, p=half_w)
        idx_half = np.array([rng.choice(tool_to_idx[k]) for k in h_picks])

        demands = [
            ("uniform", idx_unif),
            ("zipf", idx_zipf),
            ("burst_12", idx_burst),
            ("half_skew", idx_half),
        ]

        # Define archive configurations (subset of the 100 archive records!)
        arch_by_tool = [np.where(y_arch == k)[0] for k in range(50)]
        arch_configs = [
            ("full_2per", np.arange(100)),
            ("full_1per", np.array([arch_by_tool[k][0] for k in range(50)])),
            ("cov75_2per", np.concatenate([arch_by_tool[k] for k in range(38)])),
            ("cov50_2per", np.concatenate([arch_by_tool[k] for k in range(25)])),
            ("cov25_2per", np.concatenate([arch_by_tool[k] for k in range(12)])),
            ("stale_early37", np.concatenate([arch_by_tool[k] for k in range(37)])),  # missing stage-3 arrivals!
        ]

        for d_name, q_idx in demands:
            yt = y_test[q_idx]
            true_pi = np.bincount(yt, minlength=50).astype(np.float64) / len(yt)
            # For oracle_demand, smooth zeros by 1e-6 so fit_prior stays strictly positive
            t_oracle = np.maximum(true_pi, 1e-6)
            t_oracle /= t_oracle.sum()

            for a_name, a_idx in arch_configs:
                # Only evaluate coverage ablations on uniform + zipf to keep runtime crisp; full_2per on all 4 demands
                if a_name != "full_2per" and d_name not in ("uniform", "zipf"):
                    continue
                present = sorted(set(int(k) for k in y_arch[a_idx]))
                meth_accs = defaultdict(list)
                meth_b_accs = defaultdict(list)
                for f in range(7):
                    for v_i in range(4):
                        X_te = test_lp[f, q_idx, v_i, :]
                        X_ar = arch_lp[f, a_idx, v_i, :]
                        y_ar = y_arch[a_idx]
                        offsets = {}
                        offsets["raw"] = np.zeros(50)
                        if a_name == "full_2per":
                            offsets["blank"] = -blank_lp[f, :, v_i, :].mean(axis=0)
                            # True batch centering (Batch Calibration Table 1, Zhou+23)
                            offsets["batch_mean"] = -X_te.mean(axis=0)
                            u_bp, _ = cal916.fit_prior(X_te)
                            offsets["batch_pmd"] = u_bp
                            u_or, _ = cal916.fit_prior(X_te, target=t_oracle)
                            offsets["oracle_demand"] = u_or
                            u_em, _ = fit_em_label_shift(X_te, X_ar)
                            offsets["em_prior"] = u_em
                            u_bb, _, _ = fit_bbse_label_shift(X_te, X_ar, y_ar)
                            offsets["bbse_prior"] = u_bb
                        offsets["arch_mean"] = -X_ar.mean(axis=0)
                        offsets["arch_pmd_partial"] = fit_pmd_partial(X_ar, present, 50)
                        # Naive full-50 Arch-PMD even when archive is incomplete (to see failure mode!)
                        if a_name != "full_2per":
                            u_naive, _ = cal916.fit_prior(X_ar)
                            offsets["arch_pmd_naive"] = u_naive
                        for mk, u in offsets.items():
                            acc = float(((X_te + u[None, :]).argmax(-1) == yt).mean())
                            if f < 6:
                                meth_accs[mk].append(acc)
                            else:
                                meth_b_accs[mk].append(acc)
                for mk in sorted(meth_accs):
                    rec = dict(
                        panel=f"{m}_{s}", demand=d_name, archive=a_name, method=mk,
                        xy_acc=round(100.0 * float(np.mean(meth_accs[mk])), 2),
                        b_acc=round(100.0 * float(np.mean(meth_b_accs[mk])), 2),
                    )
                    rows_bench.append(rec)
            if m == "olmo7" and s == "A":
                sub = {r["method"]: r for r in rows_bench if r["panel"] == "olmo7_A" and r["demand"] == d_name and r["archive"] == "full_2per"}
                print(f"[926a-7A full_2per {d_name:10s}] " +
                      " | ".join(f"{k}={sub[k]['xy_acc']:.1f}(B:{sub[k]['b_acc']:.1f})"
                                 for k in ("raw", "blank", "batch_mean", "batch_pmd", "arch_pmd_partial", "em_prior", "bbse_prior", "oracle_demand")
                                 if k in sub),
                      flush=True)

    # 3) Test Codex's §926 Paired Relative Drift Graph Estimator on self-training (0 -> T2, 0 -> U2) and order/list shifts!
    # Here checkpoint 0 (or balanced B) is parent l0, checkpoint 1 is updated model l1, reference display is 'L' (Both) or 'F' (List), target display is 'D' (Neither)!
    for m in ("olmo7", "olmo1"):
        ctx_list = d916.load_panel_context(m, "A")
        ctx_ord = d916.load_panel_context(m, "O")
        for label, ctx in ((f"{m}_A", ctx_list), (f"{m}_O", ctx_ord)):
            test_lp = ctx["test_logp"].reshape(7, 800, 4, 50).astype(np.float64)
            arch_lp = ctx["arch_logp"].reshape(7, 100, 4, 50).astype(np.float64)
            y_test = ctx["y_true"]
            y_arch = ctx["arch_labels"]
            # Use balanced model B (index 6) as reference parent l0, each paired learner X1..Y3 as l1!
            # Reference view = 'L' (index 3, Both aids, where raw has ~0 gap!), target view = 'D' (index 0, Neither) and 'F' (index 1, List)
            for cov_label, a_idx in (
                ("full_100", np.arange(100)),
                ("cov50_50", np.concatenate([np.where(y_arch == k)[0] for k in range(25)])),
                ("stale_74", np.concatenate([np.where(y_arch == k)[0] for k in range(37)])),
            ):
                for target_v, v_name in ((0, "D"), (1, "F")):
                    acc_raw, acc_arch, acc_graph_pair, acc_graph_cur = [], [], [], []
                    cov_nodes = []
                    for f in range(6):
                        X_te = test_lp[f, :, target_v, :]
                        acc_raw.append(float((X_te.argmax(-1) == y_test).mean()))
                        present = sorted(set(int(k) for k in y_arch[a_idx]))
                        u_ap = fit_pmd_partial(arch_lp[f, a_idx, target_v, :], present, 50)
                        acc_arch.append(float(((X_te + u_ap[None, :]).argmax(-1) == y_test).mean()))
                        # Paired graph drift using parent B (ref view L=3)
                        u_gp, info = fit_paired_graph_drift(
                            arch_lp[f, a_idx, target_v, :], arch_lp[f, a_idx, 3, :],
                            arch_lp[6, a_idx, target_v, :], arch_lp[6, a_idx, 3, :],
                            shortlist_k=8, lam=0.5,
                        )
                        acc_graph_pair.append(float(((X_te + u_gp[None, :]).argmax(-1) == y_test).mean()))
                        cov_nodes.append(info["covered_nodes"])
                        # Current-model-only graph drift (no parent l0)
                        u_gc, _ = fit_paired_graph_drift(
                            arch_lp[f, a_idx, target_v, :], arch_lp[f, a_idx, 3, :],
                            None, None, shortlist_k=8, lam=0.5,
                        )
                        acc_graph_cur.append(float(((X_te + u_gc[None, :]).argmax(-1) == y_test).mean()))
                    rec = dict(
                        panel=label, coverage=cov_label, view=v_name,
                        mean_covered_nodes=round(float(np.mean(cov_nodes)), 1),
                        raw=round(100.0 * float(np.mean(acc_raw)), 2),
                        arch_pmd_partial=round(100.0 * float(np.mean(acc_arch)), 2),
                        paired_graph_parent=round(100.0 * float(np.mean(acc_graph_pair)), 2),
                        paired_graph_cur_only=round(100.0 * float(np.mean(acc_graph_cur)), 2),
                    )
                    rows_graph.append(rec)
                    if v_name == "D":
                        print(f"[926a-Graph] {label} {cov_label:8s} view={v_name} (nodes={rec['mean_covered_nodes']}): "
                              f"raw={rec['raw']:.2f} arch_part={rec['arch_pmd_partial']:.2f} "
                              f"graph_parent={rec['paired_graph_parent']:.2f} graph_cur={rec['paired_graph_cur_only']:.2f}",
                              flush=True)

    for fname, data in (("ce_lambda_sweep.csv", rows_ce), ("archive_demand_bench.csv", rows_bench), ("paired_graph_bench.csv", rows_graph)):
        with (OUT926 / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    cert = dict(
        job=os.environ.get("SLURM_JOB_ID", "local"),
        code_sha=sha_file(Path(__file__)),
        files={
            "ce_lambda_sweep": sha_file(OUT926 / "ce_lambda_sweep.csv"),
            "archive_demand_bench": sha_file(OUT926 / "archive_demand_bench.csv"),
            "paired_graph_bench": sha_file(OUT926 / "paired_graph_bench.csv"),
        },
    )
    (OUT926 / "checked.json").write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n")
    return dict(n_ce=len(rows_ce), n_bench=len(rows_bench), n_graph=len(rows_graph))


def main():
    t0 = time.monotonic()
    r925 = run_925a()
    r926 = run_926a()
    print(f"[925a/926a] COMPLETE in {time.monotonic()-t0:.1f}s: {r926}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
