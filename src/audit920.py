"""Study 920 (CPU): Independent reconstruction of Check-in 1 exploratory analyses,
novel-vs-seen stratification of crossed V(i,j), GPU spot-check plan, and external corpus census.
"""
import sqlite3
import csv, hashlib, json, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decode916 import ARMS, syntax

OUT = ROOT / "results/program/920"


def read_json(p):
    return json.loads(Path(p).read_text())


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checked(p, digest):
    p = Path(p)
    actual = sha_file(p)
    assert actual == digest, f"SHA mismatch for {p}: {actual} != {digest}"
    return p


def norm_text(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def run_reconstructions():
    root = ROOT / "results/program"
    src = root / "878"
    lock878 = read_json(src / "checked.json")["files"]

    def cohort(name):
        return read_json(checked(src / f"{name}.json", lock878[name]))

    end_items = cohort("end")
    end_truth = cohort("end_truth")
    one_truth = cohort("one_truth")
    two_truth = cohort("two_truth")
    keys = [x["key"] for x in end_items]
    truth = {x["key"]: x for x in end_truth}

    # Build strict novel-call mask (nonempty call absent from STE teaching + wave1 + wave2)
    import probe916 as p916
    teach_canon = {syntax.call(x) for x in p916.src.menus.src.old.state(3)[1]}
    prac_canon = {syntax.call(x) for x in (one_truth + two_truth)}
    all_seen_canon = teach_canon | prac_canon
    novel_strict = np.array([
        bool(truth[k]["args"]) and (syntax.call(truth[k]) not in all_seen_canon)
        for k in keys
    ], dtype=bool)
    novel_teach_only = np.array([
        bool(truth[k]["args"]) and (syntax.call(truth[k]) not in teach_canon)
        for k in keys
    ], dtype=bool)
    empty_mask = np.array([not bool(truth[k]["args"]) for k in keys], dtype=bool)
    print(f"[920] 878 end cohort n={len(keys)}: strict_novel={novel_strict.sum()}, teach_novel={novel_teach_only.sum()}, empty={empty_mask.sum()}", flush=True)

    summary = dict(
        n_end=len(keys),
        n_strict_novel=int(novel_strict.sum()),
        n_teach_novel=int(novel_teach_only.sum()),
        n_empty=int(empty_mask.sum()),
        models={},
    )
    spotcheck = {}
    csv_rows = []

    for m in ("olmo7", "olmo1"):
        v = root / "884" / m
        hashes = read_json(v / "checked.json")["files"]
        z = np.load(checked(v / "val.npz", hashes["values"]))
        meta = list(csv.DictReader(checked(v / "meta.csv", hashes["meta"]).open()))
        loc = {x["key"]: i for i, x in enumerate(meta)}
        assert len(loc) == 460 and set(keys) == set(loc) == set(truth)
        assert "".join(z["views"]) == "DFRL" and z["metrics"][0] == "joint"
        groups = sorted({(x["at"], x["api"]) for x in meta})
        api = [meta[loc[k]]["api"] for k in keys]
        idx = np.array([[i for i, a in enumerate(api) if a == g] for _, g in groups])
        assert idx.shape == (46, 10)
        rng = np.random.default_rng(50916)
        W = np.zeros((10000, 46))
        for stage in sorted({s for s, _ in groups}):
            j = [i for i, (s, _) in enumerate(groups) if s == stage]
            W[:, j] = rng.multinomial(len(j), [1 / len(j)] * len(j), size=len(W))
        W /= 46.0

        def boot_api(x):
            # x has shape (460, C)
            a = 100.0 * x[idx].mean(1)
            mean = a.mean(0)
            ci = np.percentile(W @ a, [2.5, 97.5], axis=0)
            return mean, ci[0], ci[1]

        def boot_mask(x, mask):
            # x has shape (460, C); weight only tools with >=1 item in mask, equal per item (or per active tool)
            # Compute both equal-item (cluster-bootstrapped by API) and equal-active-tool!
            active_apis = [r for r in range(46) if mask[idx[r]].any()]
            # Cluster bootstrap over APIs with weights W
            counts = np.array([mask[idx[r]].sum() for r in range(46)], dtype=float)
            sums = np.array([x[idx[r]][mask[idx[r]]].sum(0) if counts[r] > 0 else np.zeros(x.shape[1]) for r in range(46)])
            mean_item = 100.0 * sums.sum(0) / counts.sum()
            w_counts = W @ counts  # (10000,)
            w_sums = np.einsum("bk,kc->bc", W, sums)
            boot_item = 100.0 * w_sums / np.maximum(w_counts[:, None], 1e-12)
            ci_item = np.percentile(boot_item, [2.5, 97.5], axis=0)
            # Also equal-tool among active_apis
            tool_means = np.array([100.0 * sums[r] / counts[r] for r in active_apis])
            return mean_item, ci_item[0], ci_item[1], tool_means.mean(0), len(active_apis), int(mask.sum())

        values = z["values"][[loc[k] for k in keys], :, :, 0].astype(float)
        method_vals = z["values"][[loc[k] for k in keys], :, :, 1].astype(float) if z["values"].shape[-1] > 1 else None

        def raw(tag):
            return np.stack([values[:, z["labels"].tolist().index([a, tag])] for a in ARMS])

        # 1) Balanced parent B: T1 vs I1 signed contrast
        b = root / "881" / m / "B"
        accept = read_json(checked(b / "experience.json", read_json(b / "checked.json")["feedback"]))["accept"]
        dose = dict.fromkeys(api, 0)
        changes = 0
        for x in one_truth:
            D, F, R, L = accept[x["key"]]
            n = D + F + R + L
            changes += int(D * L != F * R)
            dose[syntax.hx(x["action"])] += 6 * (D * L - F * R) // max(n, 1)
        sign = np.sign([dose[a] for a in api])
        diff = raw("I1")[-1] - raw("T1")[-1]
        bal_mat = np.column_stack([diff.mean(1), -sign * (diff @ np.array([1, -1, -1, 1])) / 2.0])
        b_mean, b_lo, b_hi = boot_api(bal_mat)
        print(f"[920] {m} B movable={changes}/368 nonzero_tools={np.count_nonzero(list(dose.values()))}/46 "
              f"I-T={b_mean[0]:+.3f} [{b_lo[0]:+.2f},{b_hi[0]:+.2f}] aligned_T-I={b_mean[1]:+.3f} [{b_lo[1]:+.2f},{b_hi[1]:+.2f}]", flush=True)

        # 2) Four-way crossed selector/executor decomposition (with novel vs seen stratification!)
        S, E, P_pred = {}, {}, {}
        ref_y = None
        for tag in ("0", "T2", "U2"):
            def folder(name):
                return root / "916" / name / "selftrain" / m / tag
            plan = read_json(folder("plans") / "plan.json")
            p = np.load(checked(folder("plans") / "preds.npz", plan["preds_sha"]))
            y = p["oracle_name"]
            if ref_y is None:
                ref_y = y
            assert np.array_equal(y, ref_y) and y.shape == (7, 460, 4)
            e = raw(tag).copy()
            seen = set()
            for path in folder("decode").glob("*/calls.json"):
                calls = read_json(checked(path, read_json(path.parent / "checked.json")["calls"]))
                for arm, table in calls.items():
                    f = ARMS.index(arm)
                    seen.add(arm)
                    for (i, j), k_idx in np.ndenumerate(y[f]):
                        c = table.get(f"{i}:{j}:{k_idx}")
                        if c is not None:
                            e[f, i, j] = syntax.check(c, truth[keys[i]])[1]["joint"]
            assert seen == set(ARMS)
            E[tag] = e
            rows_s = list(csv.DictReader((folder("score") / "summary.csv").open()))
            for s in ("raw_name", "arch_prior", "oracle_name"):
                S[tag, s] = (p[s] == y).astype(float)
                P_pred[tag, s] = p[s]
                a_chk = S[tag, s] * e
                row = next(r for r in rows_s if (r["subset"], r["method"], r["metric"]) == ("all", s, "joint"))
                np.testing.assert_allclose(
                    [a_chk[:6].mean(), a_chk[:6, :, 0].mean(), a_chk[6].mean(), a_chk[6, :, 0].mean()],
                    [float(row[k]) for k in ("xy_all", "xy_D", "b_all", "b_D")],
                    rtol=0, atol=1e-10,
                )

        m_out = dict(
            balanced=dict(
                movable_records=int(changes),
                nonzero_tools=int(np.count_nonzero(list(dose.values()))),
                i_minus_t=dict(mean=float(b_mean[0]), lo=float(b_lo[0]), hi=float(b_hi[0])),
                aligned_t_minus_i=dict(mean=float(b_mean[1]), lo=float(b_lo[1]), hi=float(b_hi[1])),
            ),
            swaps={},
        )

        subsets = [
            ("all", np.ones(460, dtype=bool)),
            ("strict_novel", novel_strict),
            ("teach_novel", novel_teach_only),
            ("seen_nonempty", (~novel_strict) & (~empty_mask)),
            ("empty", empty_mask),
        ]
        arm_groups = [("XY", slice(0, 6)), ("B", slice(6, 7))]
        for tag in ("T2", "U2"):
            for s in ("raw_name", "arch_prior"):
                for grp_name, sl in arm_groups:
                    for view in ("D", "all"):
                        def val_grid(i, j):
                            u = (S[i, s] * E[j])[sl].mean(0)  # (460, 4)
                            return u.mean(1) if view == "all" else u[:, 0]
                        a00, a10, a01, a11 = [val_grid(i, j) for i, j in (("0", "0"), (tag, "0"), ("0", tag), (tag, tag))]
                        mat = np.column_stack([
                            a00, a10, a01, a11,
                            a11 - a00,
                            0.5 * ((a10 - a00) + (a11 - a01)),
                            0.5 * ((a01 - a00) + (a11 - a10)),
                            a11 - a10 - a01 + a00,
                        ])
                        for sub_name, mask in subsets:
                            if sub_name == "all":
                                mn, lo, hi = boot_api(mat)
                                t_mn, n_ap, n_it = mn, 46, 460
                            else:
                                mn, lo, hi, t_mn, n_ap, n_it = boot_mask(mat, mask)
                            rec = dict(
                                model=m, tag=tag, selector=s, group=grp_name, view=view, subset=sub_name,
                                n_items=n_it, n_apis=n_ap,
                                v00=round(float(mn[0]), 3), v10=round(float(mn[1]), 3),
                                v01=round(float(mn[2]), 3), v11=round(float(mn[3]), 3),
                                gain=round(float(mn[4]), 3), gain_lo=round(float(lo[4]), 2), gain_hi=round(float(hi[4]), 2),
                                sel=round(float(mn[5]), 3), sel_lo=round(float(lo[5]), 2), sel_hi=round(float(hi[5]), 2),
                                exec=round(float(mn[6]), 3), exec_lo=round(float(lo[6]), 2), exec_hi=round(float(hi[6]), 2),
                                inter=round(float(mn[7]), 3), inter_lo=round(float(lo[7]), 2), inter_hi=round(float(hi[7]), 2),
                                exec_eq_tool=round(float(t_mn[6]), 3), sel_eq_tool=round(float(t_mn[5]), 3),
                            )
                            csv_rows.append(rec)
                            if grp_name == "XY" and sub_name in ("all", "strict_novel", "seen_nonempty"):
                                m_out["swaps"][f"{tag}_{s}_{view}_{sub_name}"] = rec
                                if view == "D" and sub_name in ("all", "strict_novel", "seen_nonempty"):
                                    print(f"[920] {m} {tag} {s:10s} {view} {sub_name:13s} (n={n_it:3d}): "
                                          f"00={rec['v00']:5.2f} 10={rec['v10']:5.2f} 01={rec['v01']:5.2f} 11={rec['v11']:5.2f} | "
                                          f"gain={rec['gain']:+5.2f} sel={rec['sel']:+5.2f} [{rec['sel_lo']:+.2f},{rec['sel_hi']:+.2f}] "
                                          f"exec={rec['exec']:+5.2f} [{rec['exec_lo']:+.2f},{rec['exec_hi']:+.2f}] int={rec['inter']:+5.2f}",
                                          flush=True)

        # Build GPU spot-check sample (n=64: 32 selector disagreements + 32 agreements for X1, U2, D, arch_prior + raw_name)
        s0_r, s1_r = P_pred["0", "raw_name"][0, :, 0], P_pred["U2", "raw_name"][0, :, 0]
        s0_a, s1_a = P_pred["0", "arch_prior"][0, :, 0], P_pred["U2", "arch_prior"][0, :, 0]
        disagree = [i for i in range(460) if (s0_r[i] != s1_r[i]) or (s0_a[i] != s1_a[i])]
        agree = [i for i in range(460) if (s0_r[i] == s1_r[i]) and (s0_a[i] == s1_a[i])]
        rng_sp = np.random.default_rng(92001 if m == "olmo7" else 92002)
        pick_d = sorted(rng_sp.choice(disagree, size=min(32, len(disagree)), replace=False).tolist())
        pick_a = sorted(rng_sp.choice(agree, size=min(32, len(agree)), replace=False).tolist())
        spotcheck[m] = dict(
            arm="X1", tag="U2", view="D",
            n_disagree_pool=len(disagree), n_agree_pool=len(agree),
            indices=sorted(pick_d + pick_a),
            keys=[keys[i] for i in sorted(pick_d + pick_a)],
            disagree_indices=pick_d,
            agree_indices=pick_a,
        )
        summary["models"][m] = m_out

    return summary, csv_rows, spotcheck


def run_data_census():
    """Census external tool-calling corpora (APIGen/xLAM train265, ToolACE, UserToolBench) and check overlap."""
    census = {}
    # 1) Load STE 6,672 normalized queries for overlap checking
    import probe916 as p916
    ste_qs = set()
    for x in p916.src.menus.src.old.state(3)[1]:
        ste_qs.add(norm_text(x["q"]))

    # 2) Audit results/skills/api/train265_tasks.json + sealed 265/266/272 splits
    api_dir = ROOT / "results/skills/api"
    train265 = read_json(api_dir / "train265_tasks.json")
    all265_single = read_json(api_dir / "single265_tasks.json")
    # Inspect structure of train265
    sample0 = train265[0] if isinstance(train265, list) else next(iter(train265.values()))
    print(f"[920-census] train265 len={len(train265)} type={type(train265).__name__} keys={list(sample0.keys()) if isinstance(sample0, dict) else type(sample0)}", flush=True)
    train265_y = read_json(api_dir / "train265_y.json")
    print(f"[920-census] train265_y len={len(train265_y)} sample_y={str(train265_y[0] if isinstance(train265_y, list) else next(iter(train265_y.items())))[:160]}", flush=True)

    # Extract tool counts, deduplication by normalized query and canonical payload
    tool_counts = Counter()
    dedup_q = set()
    tool_dedup_q = defaultdict(set)
    tool_dedup_payload = defaultdict(set)
    ste_overlap = 0
    if isinstance(train265, list) and isinstance(train265_y, list) and len(train265) == len(train265_y):
        pairs_265 = list(zip(train265, train265_y))
    elif isinstance(train265, list) and isinstance(train265_y, dict):
        pairs_265 = [(x, train265_y.get(x.get("uid", x.get("id", "")))) for x in train265]
    else:
        pairs_265 = []

    for x, y in pairs_265:
        q = norm_text(x.get("q", x.get("query", "")))
        if q in ste_qs:
            ste_overlap += 1
        # y may be dict or list of calls
        ans = y if isinstance(y, list) else (y.get("answer", [y]) if isinstance(y, dict) else [])
        if len(ans) == 1 and isinstance(ans[0], dict):
            nm = ans[0].get("name", ans[0].get("action", ""))
            args = ans[0].get("arguments", {})
            tool_counts[nm] += 1
            dedup_q.add(q)
            tool_dedup_q[nm].add(q)
            tool_dedup_payload[nm].add(json.dumps(args, sort_keys=True))

    census["train265"] = dict(
        raw_rows=len(train265),
        single_call_tools=len(tool_counts),
        total_single_calls=sum(tool_counts.values()),
        unique_queries=len(dedup_q),
        ste_query_overlap=ste_overlap,
        tools_ge_24=sum(1 for v in tool_counts.values() if v >= 24),
        tools_ge_32=sum(1 for v in tool_counts.values() if v >= 32),
        tools_ge_40=sum(1 for v in tool_counts.values() if v >= 40),
        tools_ge_56=sum(1 for v in tool_counts.values() if v >= 56),
        tools_ge_40_dedup_q=sum(1 for v in tool_dedup_q.values() if len(v) >= 40),
        tools_ge_32_dedup_payload=sum(1 for v in tool_dedup_payload.values() if len(v) >= 32),
        top10_tools=tool_counts.most_common(10),
    )
    print(f"[920-census] train265: {census['train265']}", flush=True)

    # 3) Check overlap with held-out 265/266/272 splits (IDs & queries ONLY, never opening labels for tuning)
    protected_files = sorted(api_dir.glob("*confirm*.json")) + sorted(api_dir.glob("single265_tasks.json"))
    census["protected_265_files"] = [f.name for f in protected_files]

    # 4) Inspect eligible265.json if present & external/cl-data/{apigen,toolace,UserToolBench}
    elig_path = api_dir / "eligible265.json"
    if elig_path.exists():
        elig = read_json(elig_path)
        census["eligible265_len"] = len(elig)
        print(f"[920-census] eligible265_len={len(elig)}", flush=True)

    for sub in ("apigen", "toolace", "UserToolBench", "alfworld", "shop506", "spider", "bird462"):
        p = ROOT / "external/cl-data" / sub
        if p.exists():
            files = sorted(str(f.relative_to(p)) for f in p.rglob("*") if f.is_file())
            tot_mb = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
            census[f"cl_data_{sub}"] = dict(n_files=len(files), total_mb=round(tot_mb, 2), sample_files=files[:10])
            print(f"[920-census] cl-data/{sub}: {len(files)} files, {tot_mb:.2f} MB, sample={files[:4]}", flush=True)

    # 5) Check external/cl-code for EnterpriseOps-Gym / EvoHarnessBench / TaskBench
    cl_code = ROOT / "external/cl-code"
    if cl_code.exists():
        matches = sorted(d.name for d in cl_code.iterdir() if any(k in d.name.lower() for k in ("evo", "enterp", "task", "xlam", "tool", "alf", "shop", "pipe", "skill")))
        census["cl_code_relevant"] = matches
        print(f"[920-census] cl-code matches: {matches}", flush=True)

    return census


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    summary, csv_rows, spotcheck = run_reconstructions()
    census = run_data_census()
    summary["census"] = census
    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    summary["job"] = os.environ.get("SLURM_JOB_ID", "local")
    summary["code_sha"] = sha_file(Path(__file__))
    summary["pre_sha"] = sha_file(ROOT / "notes/920_pre.md")

    p_sum = OUT / "summary.json"
    p_csv = OUT / "swaps.csv"
    p_spot = OUT / "spotcheck_plan.json"
    p_sum.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with p_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    p_spot.write_text(json.dumps(spotcheck, indent=2, sort_keys=True) + "\n")
    cert = dict(
        job=summary["job"],
        code_sha=summary["code_sha"],
        pre_sha=summary["pre_sha"],
        files={
            "summary": sha_file(p_sum),
            "swaps": sha_file(p_csv),
            "spotcheck_plan": sha_file(p_spot),
        },
    )
    (OUT / "checked.json").write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n")
    print(f"[920] COMPLETE in {summary['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
