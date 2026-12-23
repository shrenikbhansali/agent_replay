"""Study 930: Causal dissociation of Lexical Surface Spelling vs. Semantic Schema Identity
under controlled continual replay (complementary X1/Y1 paired APIGen 32-tool benchmark).
"""
import sqlite3
import collections, json, math, os, re, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import apigen921 as ap
import calibrate916 as cal916
from couple833 import t

OUT = ROOT / "results/program/930"
VIEWS = ("D", "F", "R", "L")
MODES = ("orig", "swap_catalog", "swap_mapped", "alias_pure", "alias_mapped", "order_rev")


def build_maps(bench):
    """Build deterministic within-pair swap map and neutral fn_01..fn_32 alias map."""
    tools = bench["tools"]
    swap = {nm: nm for nm in tools}
    for st in range(3):
        grp = bench["releases"][st]
        for p in range(4):
            a_nm, b_nm = grp[2 * p], grp[2 * p + 1]
            # Confirm they have opposite signs in X1!
            assert bench["sign_X1"][a_nm] == -bench["sign_X1"][b_nm] and bench["sign_X1"][a_nm] != 0
            swap[a_nm] = b_nm
            swap[b_nm] = a_nm
    alias = {nm: f"fn_{i+1:02d}" for i, nm in enumerate(tools)}
    return swap, alias


def render_perturbed(q, view, bench, mode, swap_map, alias_map, exclude_key=None):
    """Render stage-3 prompt under one of 6 causal interface perturbations."""
    tools = bench["tools"]
    avail_arch = [x for x in bench["archive"] if x["key"] != exclude_key]

    if mode in ("orig", "order_rev"):
        nmap = {nm: nm for nm in tools}
    elif mode in ("swap_catalog", "swap_mapped"):
        nmap = swap_map
    elif mode in ("alias_pure", "alias_mapped"):
        nmap = alias_map
    else:
        raise ValueError(mode)

    disp_tools = list(reversed(tools)) if mode == "order_rev" else list(tools)
    parts = [
        "Respond with ONLY one tool call in the exact format: tool_name {\"param\": value}\n"
        "No explanations or extra text."
    ]
    if mode == "swap_mapped":
        pairs_txt = ", ".join(f"{nm}->{swap_map[nm]}" for nm in tools if swap_map[nm] != nm)
        parts.append("Renamed tools (use the NEW name in your call): " + pairs_txt)
    elif mode == "alias_mapped":
        pairs_txt = ", ".join(f"{nm}->{alias_map[nm]}" for nm in tools)
        parts.append("Tool aliases (use the NEW fn_XX alias in your call): " + pairs_txt)

    if view in ("F", "L"):
        lines = []
        for nm in disp_tools:
            pg = bench["pages"][nm]
            pl = ", ".join(f"{k}:{v.get('type','any')}" for k, v in sorted(pg["parameters"].items()))
            lines.append(f"{nmap[nm]}({pl})")
        parts.append("Available tools:\n" + "\n".join(lines))
    if view in ("R", "L"):
        qw = ap.tok_words(q)
        scored = []
        for rec in avail_arch:
            rw = ap.tok_words(rec["q"])
            jacc = len(qw & rw) / max(len(qw | rw), 1)
            scored.append((-jacc, rec["key"], rec))
        scored.sort(key=lambda z: (z[0], z[1]))
        exs = [z[2] for z in scored[:2]]
        ex_txt = "\n".join(
            f"Request: {e['q']}\nCall: {nmap[e['action']]} {ap.dump_json(e['args'])}"
            for e in exs
        )
        parts.append("Examples:\n" + ex_txt)
    parts.append(f"Request: {q}")
    return "\n\n".join(parts)


def run_folder(m, seed, arm, job):
    return ROOT / "runs" / f"alias930_{m}_{seed}_{arm}_{job}"


def dest_dir(m, seed, arm):
    return OUT / m / str(seed) / arm


def train_parent(r, bench, seed_i, arm, lr, t0):
    """Exact 4-release continual matched-batch training identical to apigen921."""
    stage_stats = []
    for st in range(4):
        inc = [x for x in bench["teach"] if x["at"] == st]
        arch_old = [x for x in bench["archive"] if x["at"] < st]
        rng_st = np.random.default_rng(seed_i * 10 + st)
        inc_pool = list(inc) * 2
        rng_st.shuffle(inc_pool)
        steps = []
        if st == 0:
            for off in range(0, len(inc_pool), 8):
                chunk = inc_pool[off:off + 8]
                batch = []
                for idx_c, x in enumerate(chunk):
                    vws = ("D", "L") if idx_c < 4 else ("F", "R")
                    for vw in vws:
                        pr = ap.render_prompt(x["q"], st, vw, bench, exclude_key=x["key"])
                        batch.append((f"st{st}_{x['key']}_{vw}", pr, x["call"], 1.0))
                steps.append(batch)
        else:
            pair_units = []
            for ps in range(st):
                grp = bench["releases"][ps]
                for p in range(4):
                    a_nm, b_nm = grp[2 * p], grp[2 * p + 1]
                    a_recs = [x for x in arch_old if x["action"] == a_nm]
                    b_recs = [x for x in arch_old if x["action"] == b_nm]
                    for rk in range(2):
                        pair_units.append((a_recs[rk], b_recs[rk]))
            n_steps_st = len(inc_pool) // 4
            old_cycle = []
            while len(old_cycle) < n_steps_st * 2:
                cp = list(pair_units)
                rng_st.shuffle(cp)
                old_cycle.extend(cp)
            for step_i in range(n_steps_st):
                batch = []
                for idx_c, x in enumerate(inc_pool[4 * step_i:4 * (step_i + 1)]):
                    vws = ("D", "L") if idx_c < 2 else ("F", "R")
                    for vw in vws:
                        pr = ap.render_prompt(x["q"], st, vw, bench, exclude_key=x["key"])
                        batch.append((f"st{st}_{x['key']}_{vw}", pr, x["call"], 1.0))
                for a_x, b_x in old_cycle[2 * step_i:2 * (step_i + 1)]:
                    s_a = bench["sign_X1"][a_x["action"]] * (1 if arm == "X1" else -1)
                    for rec_x, s_val in ((a_x, s_a), (b_x, -s_a)):
                        vws = ("D", "L") if s_val == 1 else ("F", "R")
                        for vw in vws:
                            pr = ap.render_prompt(rec_x["q"], st, vw, bench, exclude_key=rec_x["key"])
                            batch.append((f"st{st}_{rec_x['key']}_{vw}", pr, rec_x["call"], 1.0))
                steps.append(batch)
        st_info = ap.train_steps(r, steps, lr)
        stage_stats.append(dict(stage=st, **st_info))
        print(f"[930] trained {r.name} s={seed_i} {arm} stage={st} {st_info} {time.monotonic()-t0:.1f}s", flush=True)
    return stage_stats


def run_gpu(m, seed, arm):
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    assert m in ("olmo1", "olmo7") and arm in ("X1", "Y1")
    seed_i = int(seed)
    bench = ap.build_apigen_stream()
    tools = bench["tools"]
    swap_map, alias_map = build_maps(bench)
    alias_list = [alias_map[nm] for nm in tools]

    d = run_folder(m, seed_i, arm, slurm)
    d.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    lr = 1e-4
    r = t.actor(m, d, seed_i, lr)

    stage_stats = train_parent(r, bench, seed_i, arm, lr, t0)
    wt_sha = ap.core.save(r, d / "parent.safetensors")

    npz_d = {}
    gens = {}
    for md in MODES:
        cand_names = alias_list if md.startswith("alias") else tools
        dev_pr = [render_perturbed(x["q"], vw, bench, md, swap_map, alias_map, exclude_key=x["key"])
                  for x in bench["dev_eval"] for vw in VIEWS]
        ar_pr = [render_perturbed(x["q"], vw, bench, md, swap_map, alias_map, exclude_key=x["key"])
                 for x in bench["archive"] for vw in VIEWS]
        dlp = ap.score_trie_32(r, dev_pr, cand_names).reshape(256, 4, 32)
        alp = ap.score_trie_32(r, ar_pr, cand_names).reshape(64, 4, 32)
        txts = ap.generate_batch(r, dev_pr, max_new=96, bs=64)
        npz_d[f"dev_{md}"] = dlp.astype(np.float32)
        npz_d[f"arch_{md}"] = alp.astype(np.float32)
        gens[md] = txts
        print(f"[930] evaluated {m} s={seed_i} {arm} mode={md:12s} {time.monotonic()-t0:.1f}s", flush=True)

    np.savez_compressed(d / "logp.npz", **npz_d)
    (d / "outputs.json").write_text(json.dumps(gens, separators=(",", ":")) + "\n")
    seal = dict(
        model=m, seed=seed_i, arm=arm, job=slurm, gpu=torch.cuda.get_device_name(0),
        code_sha=ap.sha_file(Path(__file__)), pre_sha=ap.sha_file(ROOT / "notes/930_pre.md"),
        adapter_sha=wt_sha, stage_stats=stage_stats,
        logp_sha=ap.sha_file(d / "logp.npz"), out_sha=ap.sha_file(d / "outputs.json"),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[930] SEALED {m} s={seed_i} {arm} in {seal['elapsed_sec']}s", flush=True)


def run_verify(job, m, seed, arm):
    seed_i = int(seed)
    d = run_folder(m, seed_i, arm, job)
    seal = ap.load_json(d / "sealed.json")
    assert seal["job"] == job and seal["logp_sha"] == ap.sha_file(d / "logp.npz") and seal["out_sha"] == ap.sha_file(d / "outputs.json")
    bench = ap.build_apigen_stream()
    tools = bench["tools"]
    tool_idx = {nm: i for i, nm in enumerate(tools)}
    swap_map, alias_map = build_maps(bench)
    arm_mult = 1 if arm == "X1" else -1
    sem_sign_tool = np.array([bench["sign_X1"][nm] * arm_mult for nm in tools], dtype=int)
    q_sem_sign = np.array([sem_sign_tool[tool_idx[x["action"]]] for x in bench["dev_eval"]], dtype=int)
    paired_q = (q_sem_sign != 0)
    paired_t = np.where(sem_sign_tool != 0)[0]
    v_signs = np.array([1.0, -1.0, -1.0, 1.0])
    # Aided-only contrast: L (+1) vs mean(F, R) (-1) -> critical for swap_catalog & alias_pure where D has no catalog!
    v_aided = np.array([0.0, -0.5, -0.5, 1.0])

    z = np.load(d / "logp.npz")
    gens = ap.load_json(d / "outputs.json")

    res = {}
    for md in MODES:
        dlp = z[f"dev_{md}"].astype(np.float64)   # (256, 4, 32)
        alp = z[f"arch_{md}"].astype(np.float64)  # (64, 4, 32)
        assert np.isfinite(dlp).all() and np.exp(dlp).sum(-1).max() <= 1.0002

        if md in ("orig", "order_rev"):
            target_idx = np.array([tool_idx[x["action"]] for x in bench["dev_eval"]], dtype=np.int64)
            target_names = [x["action"] for x in bench["dev_eval"]]
        elif md in ("swap_catalog", "swap_mapped"):
            target_idx = np.array([tool_idx[swap_map[x["action"]]] for x in bench["dev_eval"]], dtype=np.int64)
            target_names = [swap_map[x["action"]] for x in bench["dev_eval"]]
        else:
            # In alias_pure / alias_mapped, column index i corresponds to alias_map[tools[i]] == fn_{i+1:02d}!
            target_idx = np.array([tool_idx[x["action"]] for x in bench["dev_eval"]], dtype=np.int64)
            target_names = [alias_map[x["action"]] for x in bench["dev_eval"]]

        # Grade greedy calls against the PERTURBED ground-truth target name + exact args!
        jm = np.zeros((256, 4), dtype=float)
        nm_ok = np.zeros((256, 4), dtype=float)
        old_nm_ok = np.zeros((256, 4), dtype=float)  # How often model reverts to the OLD unswapped name!
        txts = gens[md]
        for i, x in enumerate(bench["dev_eval"]):
            truth_new = dict(action=target_names[i], args=x["args"])
            truth_old = dict(action=x["action"], args=x["args"])
            for vi in range(4):
                g_new = ap.grade_text(txts[4 * i + vi], truth_new)
                g_old = ap.grade_text(txts[4 * i + vi], truth_old)
                jm[i, vi] = g_new["joint"]
                nm_ok[i, vi] = g_new["method"]
                old_nm_ok[i, vi] = g_old["method"]

        u_ap = np.stack([cal916.fit_prior(alp[:, vi, :])[0] for vi in range(4)], axis=0)
        ok_raw = (dlp.argmax(-1) == target_idx[:, None]).astype(float)
        ok_arch = ((dlp + u_ap[None, :, :]).argmax(-1) == target_idx[:, None]).astype(float)

        # Signed accuracy gap oriented by SEMANTIC task sign s_sem:
        # Positive = follows SEMANTIC identity; Negative in swap_* = follows LEXICAL surface string!
        def sem_gaps(mat):
            g_all = float(np.mean(q_sem_sign[paired_q] * ((mat[paired_q] @ v_signs) / 2.0)))
            g_aid = float(np.mean(q_sem_sign[paired_q] * (mat[paired_q] @ v_aided)))
            return round(100.0 * g_all, 2), round(100.0 * g_aid, 2), round(100.0 * float(mat.mean()), 2), round(100.0 * float(mat[:, 1:].mean()), 2)

        # Direct centered trie log-score shift along v_signs & v_aided, oriented by SEMANTIC column sign!
        # Wait: in swap_*, candidate column `c` IS lexical string `tools[c]`.
        # On a prompt for semantic task `A` (sign s_A), the NEW target column is `B` (whose lexical sign is -s_A).
        # Measure: mean over paired queries q of: s_sem(q) * [c_lp(q, target_new(q)) - c_lp(q, orig_name(q))]?
        # Even cleaner: measure per-query centered score of the TRUE target column under both full & aided contrasts!
        c_lp = dlp - dlp.mean(axis=-1, keepdims=True)  # (256, 4, 32)
        rows_q = np.arange(256)
        tgt_lp = c_lp[rows_q, :, target_idx]  # (256, 4) centered log-prob of the active ground-truth target!
        logodds_all_sem = float(np.mean(q_sem_sign[paired_q] * ((tgt_lp[paired_q] @ v_signs) / 4.0)))
        logodds_aid_sem = float(np.mean(q_sem_sign[paired_q] * ((tgt_lp[paired_q] @ v_aided) / 2.0)))
        # Also measure pure column-level prior offset (-u_ap) aligned with column's training sign!
        u_int_all = (-u_ap * v_signs[:, None]).mean(axis=0)
        u_int_aid = (-u_ap * v_aided[:, None]).sum(axis=0) / 2.0
        col_prior_all = float(np.mean(u_int_all[paired_t] * sem_sign_tool[paired_t]))
        col_prior_aid = float(np.mean(u_int_aid[paired_t] * sem_sign_tool[paired_t]))

        jr = sem_gaps(jm)
        nr = sem_gaps(nm_ok)
        tr_r = sem_gaps(ok_raw)
        tr_a = sem_gaps(ok_arch)
        res[md] = dict(
            joint_sem_gap_all=jr[0], joint_sem_gap_aided=jr[1], joint_all=jr[2], joint_aided=jr[3],
            name_sem_gap_all=nr[0], name_sem_gap_aided=nr[1], name_all=nr[2], name_aided=nr[3],
            reverted_old_name_aided=round(100.0 * float(old_nm_ok[:, 1:].mean()), 2),
            trie_raw_sem_gap_all=tr_r[0], trie_raw_sem_gap_aided=tr_r[1], trie_raw_all=tr_r[2], trie_raw_aided=tr_r[3],
            trie_arch_sem_gap_all=tr_a[0], trie_arch_sem_gap_aided=tr_a[1], trie_arch_all=tr_a[2], trie_arch_aided=tr_a[3],
            tgt_logodds_sem_all=round(logodds_all_sem, 4),
            tgt_logodds_sem_aided=round(logodds_aid_sem, 4),
            col_prior_all=round(col_prior_all, 4),
            col_prior_aided=round(col_prior_aid, 4),
        )

    out_d = dest_dir(m, seed_i, arm)
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    p_sum.write_text(json.dumps(dict(model=m, seed=seed_i, arm=arm, modes=res), indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=ap.sha_file(d / "sealed.json"), summary=ap.sha_file(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[930-v] CERTIFIED {m} s={seed_i} {arm}:", flush=True)
    for md in MODES:
        r_m = res[md]
        print(f"  {md:12s} | trie_raw_sem(all/aid)={r_m['trie_raw_sem_gap_all']:+6.2f}/{r_m['trie_raw_sem_gap_aided']:+6.2f} "
              f"(acc={r_m['trie_raw_aided']:5.1f} arch={r_m['trie_arch_aided']:5.1f}) | "
              f"logodds_sem(all/aid)={r_m['tgt_logodds_sem_all']:+.3f}/{r_m['tgt_logodds_sem_aided']:+.3f} | "
              f"joint_sem(aid)={r_m['joint_sem_gap_aided']:+6.2f}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cmd, *rest = sys.argv[1:]
    if cmd == "run":
        run_gpu(*rest)
    elif cmd == "verify":
        run_verify(*rest)
    elif cmd == "pair":
        m, seed = rest
        for arm in ("X1", "Y1"):
            run_gpu(m, seed, arm)
    elif cmd == "verify_pair":
        job, m, seed = rest
        for arm in ("X1", "Y1"):
            run_verify(job, m, seed, arm)
    else:
        raise SystemExit("Usage: run|verify|pair|verify_pair ...")
