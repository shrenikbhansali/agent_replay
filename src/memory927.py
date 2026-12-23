"""Study 927: Co-Evolution of Agent Memory & Model Weights on 100%-Non-Empty APIGen.

Tests:
  1. Memory-only evolution (W0 x {M_stale, M_fresh, M_res, M_noisy})
  2. Co-evolving Memory + Ordinary Recorded-Success Replay (WT_Mstale vs WT_Mfresh)
  3. Co-Design Policy: Evolving Verified Memory as Discovery Engine + Cross-Display Self-Distillation (WSD_Mfresh)
  4. Direct 2x2 Test-Time Crossing of Weights x Memory ({W0, WT_Mstale, WT_Mfresh, WSD_Mfresh} x {M_stale, M_fresh})
"""
import sqlite3
import collections, hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import apigen921 as ap
import schoollm as core
from couple833 import t

OUT = ROOT / "results/program/927"
VIEWS = ("D", "F", "R", "L")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def hx(obj):
    return sha_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def load_json(p):
    return json.loads(Path(p).read_text())


def render_with_mem(q, stage, view, bench, mem_bank, exclude_key=None):
    avail_tools = sorted(nm for st in range(stage + 1) for nm in bench["releases"][st])
    avail_mem = [x for x in mem_bank if x.get("at", 0) <= stage and x["key"] != exclude_key]
    parts = [
        "Respond with ONLY one tool call in the exact format: tool_name {\"param\": value}\n"
        "No explanations or extra text."
    ]
    if view in ("F", "L"):
        lines = []
        for nm in avail_tools:
            pg = bench["pages"][nm]
            pl = ", ".join(f"{k}:{v.get('type','any')}" for k, v in sorted(pg["parameters"].items()))
            lines.append(f"{nm}({pl})")
        parts.append("Available tools:\n" + "\n".join(lines))
    if view in ("R", "L"):
        qw = ap.tok_words(q)
        scored = []
        for idx, rec in enumerate(avail_mem):
            rw = ap.tok_words(rec["q"])
            jacc = len(qw & rw) / max(len(qw | rw), 1)
            scored.append((-jacc, -rec.get("wave", 0), rec["key"], idx, rec))
        scored.sort(key=lambda z: (z[0], z[1], z[2], z[3]))
        exs = [z[4] for z in scored[:2]]
        ex_txt = "\n".join(f"Request: {e['q']}\nCall: {e['call']}" for e in exs)
        parts.append("Examples:\n" + ex_txt)
    parts.append(f"Request: {q}")
    return "\n\n".join(parts)


def make_reservoir(base_arch, new_recs, max_new_per_tool=2):
    by_tool = collections.defaultdict(list)
    for rec in new_recs:
        by_tool[rec["action"]].append(rec)
    res = list(base_arch)
    for nm in sorted(by_tool):
        res.extend(by_tool[nm][-max_new_per_tool:])
    return res


def eval_with_mem(r, bench, mem_bank, tag_label, bs=64):
    eval_items = bench["dev_eval"]
    prompts, meta = [], []
    for it in eval_items:
        for v in VIEWS:
            prompts.append(render_with_mem(it["q"], 3, v, bench, mem_bank, exclude_key=it["key"]))
            meta.append((it, v))
    raw_texts = ap.generate_batch(r, prompts, max_new=96, bs=bs)
    records = {}
    for (it, v), txt in zip(meta, raw_texts):
        gr = ap.grade_text(txt, it)
        records[f"{it['key']}:{v}"] = dict(text=txt, **gr)
    hits = 0
    for it in eval_items:
        qw = ap.tok_words(it["q"])
        avail = [x for x in mem_bank if x["key"] != it["key"]]
        scored = sorted(
            ((-len(qw & ap.tok_words(x["q"])) / max(len(qw | ap.tok_words(x["q"])), 1), -x.get("wave", 0), x["key"], i, x)
             for i, x in enumerate(avail)),
            key=lambda z: (z[0], z[1], z[2], z[3]),
        )
        top2 = [z[4] for z in scored[:2]]
        if any(x.get("action") == it["action"] and x.get("valid", 1) == 1 for x in top2):
            hits += 1
    hit_rate = round(100.0 * hits / len(eval_items), 2)
    return dict(tag=tag_label, mem_size=len(mem_bank), retr_hit_pct=hit_rate, records=records)


def collect_wave_one_attempt(r, bench, wave_items, mem_bank, seed_tag, wave_idx, bs=64):
    prompts, chosen = [], []
    for it in wave_items:
        v_idx = int(hx([seed_tag, "v", wave_idx, it["key"]])[-2:], 16) % 4
        v = VIEWS[v_idx]
        prompts.append(render_with_mem(it["q"], 3, v, bench, mem_bank, exclude_key=it["key"]))
        chosen.append((it, v))
    texts = ap.generate_batch(r, prompts, max_new=96, bs=bs)
    accepted, noisy_all = [], []
    by_view = {v: [0, 0] for v in VIEWS}
    for (it, v), txt in zip(chosen, texts):
        gr = ap.grade_text(txt, it)
        by_view[v][1] += 1
        by_view[v][0] += gr["joint"]
        clean_txt = txt.strip().splitlines()[0].strip() if txt.strip() else ""
        noisy_all.append(dict(
            key=f"w{wave_idx}_{it['key']}", q=it["q"], action=it["action"],
            call=it["call"] if gr["joint"] else clean_txt, at=it["at"], wave=wave_idx, valid=gr["joint"],
        ))
        if gr["joint"] == 1:
            accepted.append(dict(
                key=f"w{wave_idx}_{it['key']}", orig_key=it["key"], q=it["q"],
                action=it["action"], call=it["call"], at=it["at"], wave=wave_idx, view=v, valid=1,
            ))
    return accepted, noisy_all, dict(
        verifier_calls=len(wave_items), n_acc=len(accepted),
        acc_rate=round(100.0 * len(accepted) / len(wave_items), 2),
        by_view={v: f"{a}/{n}" for v, (a, n) in by_view.items()},
    )


def collect_wave_aided_L(r, bench, wave_items, mem_bank, wave_idx, bs=64):
    prompts = [render_with_mem(it["q"], 3, "L", bench, mem_bank, exclude_key=it["key"]) for it in wave_items]
    texts = ap.generate_batch(r, prompts, max_new=96, bs=bs)
    accepted = []
    for it, txt in zip(wave_items, texts):
        gr = ap.grade_text(txt, it)
        if gr["joint"] == 1:
            accepted.append(dict(
                key=f"w{wave_idx}_{it['key']}", orig_key=it["key"], q=it["q"],
                action=it["action"], call=it["call"], at=it["at"], wave=wave_idx, view="L", valid=1,
            ))
    return accepted, dict(
        verifier_calls=len(wave_items), n_acc=len(accepted),
        acc_rate=round(100.0 * len(accepted) / len(wave_items), 2),
    )


def train_balanced_parent(r, bench, seed_i, lr, t0):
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
            occ = collections.Counter()
            for step_i in range(n_steps_st):
                batch = []
                for idx_c, x in enumerate(inc_pool[4 * step_i:4 * (step_i + 1)]):
                    vws = ("D", "L") if idx_c < 2 else ("F", "R")
                    for vw in vws:
                        pr = ap.render_prompt(x["q"], st, vw, bench, exclude_key=x["key"])
                        batch.append((f"st{st}_{x['key']}_{vw}", pr, x["call"], 1.0))
                for a_x, b_x in old_cycle[2 * step_i:2 * (step_i + 1)]:
                    s_a = 1 if occ[a_x["key"]] % 2 == 0 else -1
                    occ[a_x["key"]] += 1
                    for rec_x, s_val in ((a_x, s_a), (b_x, -s_a)):
                        vws = ("D", "L") if s_val == 1 else ("F", "R")
                        for vw in vws:
                            pr = ap.render_prompt(rec_x["q"], st, vw, bench, exclude_key=rec_x["key"])
                            batch.append((f"st{st}_{rec_x['key']}_{vw}", pr, rec_x["call"], 1.0))
                steps.append(batch)
        st_info = ap.train_steps(r, steps, lr)
        stage_stats.append(dict(stage=st, **st_info))
        print(f"[927] parent stage={st} {st_info} {time.monotonic()-t0:.1f}s", flush=True)
    return stage_stats


def build_lessons_T(accepted, bench, mem_bank, seed_tag, wave_idx, batch_size=8, epochs=2):
    rng = np.random.default_rng(int(hx([seed_tag, "T", wave_idx])[:8], 16))
    rows = []
    for rec in accepted:
        p = render_with_mem(rec["q"], 3, rec["view"], bench, mem_bank, exclude_key=rec["orig_key"])
        rows.append((rec["key"], p, rec["call"], 1.0))
    steps = []
    for ep in range(epochs):
        idx = rng.permutation(len(rows))
        for i in range(0, len(idx), batch_size):
            steps.append([rows[j] for j in idx[i:i + batch_size]])
    return steps


def build_lessons_SD4(accepted, bench, mem_bank, seed_tag, wave_idx, batch_size=8, epochs=1):
    rng = np.random.default_rng(int(hx([seed_tag, "SD4", wave_idx])[:8], 16))
    rows = []
    for rec in accepted:
        for v in VIEWS:
            p = render_with_mem(rec["q"], 3, v, bench, mem_bank, exclude_key=rec["orig_key"])
            rows.append((f"{rec['key']}:{v}", p, rec["call"], 0.5))
    steps = []
    for ep in range(epochs):
        idx = rng.permutation(len(rows))
        for i in range(0, len(idx), batch_size):
            steps.append([rows[j] for j in idx[i:i + batch_size]])
    return steps


def run_train(model_name, seed):
    import torch
    t0 = time.monotonic()
    job = os.environ.get("SLURM_JOB_ID", "local")
    run_dir = ROOT / "runs" / f"memory927_{model_name}_{seed}_{job}"
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    bench = ap.build_apigen_stream()
    seed_i = int(seed)
    lr = 1e-4
    lr_wave = 5e-5
    bs_gen = 64 if model_name == "olmo7" else 128

    print(f"[927] model={model_name} seed={seed_i} job={job} tools=32 novel={bench['n_novel_strict']}/256", flush=True)
    r = t.actor(model_name, run_dir, seed_i, lr)
    parent_bill = train_balanced_parent(r, bench, seed_i, lr, t0)
    parent_path = run_dir / "parent.safetensors"
    core.save(r, parent_path)

    M_stale = [dict(x, wave=0, valid=1) for x in bench["archive"]]
    evals = {}
    bills = dict(parent=parent_bill)

    # 1. W0 x M_stale + Wave-1 memory-only controls (M_fresh1, M_res1, M_noisy1)
    evals["W0_Mstale"] = eval_with_mem(r, bench, M_stale, "W0_Mstale", bs=bs_gen)
    w1_acc_oa, w1_noisy_oa, w1_stat_oa = collect_wave_one_attempt(r, bench, bench["wave1"], M_stale, f"{seed_i}_oa", 1, bs=bs_gen)
    bills["w1_oa_from_W0"] = w1_stat_oa
    M_fresh_w1 = M_stale + w1_acc_oa
    M_res_w1 = make_reservoir(M_stale, w1_acc_oa, max_new_per_tool=2)
    M_noisy_w1 = M_stale + w1_noisy_oa

    evals["W0_Mfresh1"] = eval_with_mem(r, bench, M_fresh_w1, "W0_Mfresh1", bs=bs_gen)
    evals["W0_Mres1"] = eval_with_mem(r, bench, M_res_w1, "W0_Mres1", bs=bs_gen)
    evals["W0_Mnoisy1"] = eval_with_mem(r, bench, M_noisy_w1, "W0_Mnoisy1", bs=bs_gen)
    print(f"[927] W0 memory controls done (w1_acc={len(w1_acc_oa)}/384, {time.monotonic()-t0:.1f}s)", flush=True)

    # 2. WT_Mstale: 2-wave 1-attempt own-stream recorded-success replay with STATIC M_stale
    core.loadweights(r, parent_path)
    st1 = build_lessons_T(w1_acc_oa, bench, M_stale, f"{seed_i}_WTs", 1)
    b1 = ap.train_steps(r, st1, lr_wave)
    w2_acc_ts, _, w2_stat_ts = collect_wave_one_attempt(r, bench, bench["wave2"], M_stale, f"{seed_i}_WTs", 2, bs=bs_gen)
    st2 = build_lessons_T(w2_acc_ts, bench, M_stale, f"{seed_i}_WTs", 2)
    b2 = ap.train_steps(r, st2, lr_wave)
    bills["WT_Mstale"] = dict(w1=w1_stat_oa, train1=b1, w2=w2_stat_ts, train2=b2, verifier_calls=768)
    evals["WTs_Mstale"] = eval_with_mem(r, bench, M_stale, "WTs_Mstale", bs=bs_gen)
    evals["WTs_Mfresh1"] = eval_with_mem(r, bench, M_fresh_w1, "WTs_Mfresh1", bs=bs_gen)
    print(f"[927] WT_Mstale done (w2_acc={len(w2_acc_ts)}/384, {time.monotonic()-t0:.1f}s)", flush=True)

    # 3. WT_Mfresh: 2-wave 1-attempt own-stream recorded-success replay WITH EVOLVING M_fresh
    core.loadweights(r, parent_path)
    st1 = build_lessons_T(w1_acc_oa, bench, M_stale, f"{seed_i}_WTf", 1)
    b1 = ap.train_steps(r, st1, lr_wave)
    w2_acc_tf, _, w2_stat_tf = collect_wave_one_attempt(r, bench, bench["wave2"], M_fresh_w1, f"{seed_i}_WTf", 2, bs=bs_gen)
    M_fresh_tf2 = M_fresh_w1 + w2_acc_tf
    st2 = build_lessons_T(w2_acc_tf, bench, M_fresh_w1, f"{seed_i}_WTf", 2)
    b2 = ap.train_steps(r, st2, lr_wave)
    bills["WT_Mfresh"] = dict(w1=w1_stat_oa, train1=b1, w2=w2_stat_tf, train2=b2, verifier_calls=768, final_mem=len(M_fresh_tf2))
    evals["WTf_Mfresh"] = eval_with_mem(r, bench, M_fresh_tf2, "WTf_Mfresh", bs=bs_gen)
    evals["WTf_Mstale"] = eval_with_mem(r, bench, M_stale, "WTf_Mstale", bs=bs_gen)
    core.loadweights(r, parent_path)
    evals["W0_Mfresh2"] = eval_with_mem(r, bench, M_fresh_tf2, "W0_Mfresh2", bs=bs_gen)
    print(f"[927] WT_Mfresh done (w2_acc={len(w2_acc_tf)}/384, mem={len(M_fresh_tf2)}, {time.monotonic()-t0:.1f}s)", flush=True)

    # 4. WSD_Mfresh: Co-Design Policy (Evolving Verified Memory + Aided-L Discovery + DFRL Self-Distillation)
    core.loadweights(r, parent_path)
    w1_acc_L, w1_stat_L = collect_wave_aided_L(r, bench, bench["wave1"], M_stale, 1, bs=bs_gen)
    M_fresh_sd1 = M_stale + w1_acc_L
    st1 = build_lessons_SD4(w1_acc_L, bench, M_stale, f"{seed_i}_WSDf", 1)
    b1 = ap.train_steps(r, st1, lr_wave)
    w2_acc_L, w2_stat_L = collect_wave_aided_L(r, bench, bench["wave2"], M_fresh_sd1, 2, bs=bs_gen)
    M_fresh_sd2 = M_fresh_sd1 + w2_acc_L
    st2 = build_lessons_SD4(w2_acc_L, bench, M_fresh_sd1, f"{seed_i}_WSDf", 2)
    b2 = ap.train_steps(r, st2, lr_wave)
    bills["WSD_Mfresh"] = dict(w1=w1_stat_L, train1=b1, w2=w2_stat_L, train2=b2, verifier_calls=768, final_mem=len(M_fresh_sd2))
    evals["WSDf_Mfresh"] = eval_with_mem(r, bench, M_fresh_sd2, "WSDf_Mfresh", bs=bs_gen)
    evals["WSDf_Mstale"] = eval_with_mem(r, bench, M_stale, "WSDf_Mstale", bs=bs_gen)
    core.loadweights(r, parent_path)
    evals["W0_Msd2"] = eval_with_mem(r, bench, M_fresh_sd2, "W0_Msd2", bs=bs_gen)
    parent_path.unlink(missing_ok=True)

    out_path = run_dir / "outputs.json"
    out_path.write_text(json.dumps(dict(model=model_name, seed=seed_i, bills=bills, evals=evals), indent=1))
    sealed = dict(
        study="927", model=model_name, seed=seed_i, job=job,
        elapsed_s=round(time.monotonic() - t0, 1),
        outputs_sha=sha_file(out_path),
        code_sha=sha_file(__file__),
    )
    (run_dir / "sealed.json").write_text(json.dumps(sealed, indent=2))
    print(f"[927] SEALED {run_dir} in {sealed['elapsed_s']}s", flush=True)


def run_verify(gpu_job, model_name, seed):
    run_dir = ROOT / "runs" / f"memory927_{model_name}_{seed}_{gpu_job}"
    sealed = load_json(run_dir / "sealed.json")
    out_path = run_dir / "outputs.json"
    assert sha_file(out_path) == sealed["outputs_sha"], "outputs hash mismatch"
    data = load_json(out_path)
    bench = ap.build_apigen_stream()
    truth_by_key = {it["key"]: it for it in bench["dev_eval"]}
    novel_keys = {it["key"] for it in bench["dev_eval"] if it["novel_strict"]}
    seen_keys = {it["key"] for it in bench["dev_eval"] if not it["novel_strict"]}

    summary_rows = {}
    for tag, block in sorted(data["evals"].items()):
        recs = block["records"]
        assert len(recs) == 256 * 4, (tag, len(recs))
        by_v = {v: [] for v in VIEWS}
        by_v_nov = {v: [] for v in VIEWS}
        by_v_seen = {v: [] for v in VIEWS}
        by_v_name = {v: [] for v in VIEWS}
        for k, it in truth_by_key.items():
            for v in VIEWS:
                rec = recs[f"{k}:{v}"]
                gr = ap.grade_text(rec["text"], it)
                assert gr["joint"] == rec["joint"] and gr["method"] == rec["method"], (tag, k, v)
                by_v[v].append(gr["joint"])
                by_v_name[v].append(gr["method"])
                if k in novel_keys:
                    by_v_nov[v].append(gr["joint"])
                else:
                    by_v_seen[v].append(gr["joint"])
        row = dict(
            mem_size=block["mem_size"],
            retr_hit_pct=block["retr_hit_pct"],
            D=round(100.0 * float(np.mean(by_v["D"])), 2),
            F=round(100.0 * float(np.mean(by_v["F"])), 2),
            R=round(100.0 * float(np.mean(by_v["R"])), 2),
            L=round(100.0 * float(np.mean(by_v["L"])), 2),
            all=round(100.0 * float(np.mean([x for v in VIEWS for x in by_v[v]])), 2),
            D_novel=round(100.0 * float(np.mean(by_v_nov["D"])), 2),
            L_novel=round(100.0 * float(np.mean(by_v_nov["L"])), 2),
            all_novel=round(100.0 * float(np.mean([x for v in VIEWS for x in by_v_nov[v]])), 2),
            D_seen=round(100.0 * float(np.mean(by_v_seen["D"])), 2),
            L_to_D_cliff=round(100.0 * (float(np.mean(by_v["D"])) - float(np.mean(by_v["L"]))), 2),
            D_name=round(100.0 * float(np.mean(by_v_name["D"])), 2),
            L_name=round(100.0 * float(np.mean(by_v_name["L"])), 2),
        )
        summary_rows[tag] = row

    dest = OUT / model_name / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    summary = dict(model=model_name, seed=int(seed), bills=data["bills"], policies=summary_rows)
    sum_path = dest / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    cert = dict(
        gpu=str(gpu_job), cpu=os.environ.get("SLURM_JOB_ID", "local"),
        sealed=sha_file(run_dir / "sealed.json"), summary=sha_file(sum_path),
    )
    (dest / "checked.json").write_text(json.dumps(cert, indent=2, sort_keys=True))
    print(f"[927 VERIFIED] {model_name} {seed} -> {dest}", flush=True)
    for k, r in summary_rows.items():
        print(f"  {k:12s} | mem={r['mem_size']:3d} hit={r['retr_hit_pct']:5.1f}% | D={r['D']:5.2f} (nov={r['D_novel']:5.2f}) R={r['R']:5.2f} L={r['L']:5.2f} all={r['all']:5.2f} | L->D={r['L_to_D_cliff']:+6.2f}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        run_train(sys.argv[2], sys.argv[3])
    elif cmd == "verify":
        run_verify(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")
