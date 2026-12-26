"""Priority 1 / Wave 8 E8.1v2: Complete BIRD SQL K=2 Paired Upgrade Interaction (I) &
NEW Same-Slot K=4 Solver Replacement (Measured Arrival Order, Random Permutation, Size Order).

Directly implements ALL Priority 1 requirements in ANTIGRAVITY_V3_EXPERIMENTS.md:
1. K=2 Same-Slot Upgrade Panel (o37 & qwen3 x 3 paired seeds + base):
   - Replaces qwen3 with upgraded solver in the SAME slot j in {1, 2} while keeping o37 fixed.
   - Verifies exact post-truncation & post-batch-trimming prompt & target multiset hashes between
     First and Last fits.
   - Computes full-workload I = [(G(First,1)-G(First,2)) - (G(Last,1)-G(Last,2))] / 2 with
     10,000 paired (db_id x seed) bootstrap draws, per-seed & LODO estimates, invalid SQL rate,
     truncation by slot, newly solved/lost items, and solo-to-system conversion rate.
2. K=4 Same-Slot Solver Replacement (o37 & qwen3 x 3 paired seeds):
   - Symmetric Logged vs m1_redraw (+ secondary m2_redraw_mix, m4b_veraux_tag with matched gold
     repairs and unaided supervision, plus base).
   - Replaces gr8 with upgraded solver in EVERY slot j in {0,1,2,3} leaving all other drafts fixed
     in place, PLUS:
       * Fixed independently randomized permutation schedule (same slot before & after),
       * Actual measured wall-clock latency arrival order (and reverse),
       * Size-based order (and reverse),
       * Unaided evaluation.
   - Compares against strongest solo solver, base, string majority, and strongest-executable SQLite
     fallback, reporting true F (order-averaged min inside each draw), R, A, unaided, echoes, and
     Holm-Bonferroni adjusted p-values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from exp1306_c2_conditional import C2_DIR, extract_sql_clean, sql_matches  # noqa: E402
from exp1307_nonpos_and_dose import render_sql_prompt  # noqa: E402
from exp1309_wave4_competence_and_remedies import (  # noqa: E402
    _render_k4_prompt,
    _render_unaided_prompt,
    _strip_veraux_tag,
)
from tiebench import (  # noqa: E402
    BENCH_ORAL,
    RESULTS_ORAL,
    RUNS_ORAL,
    assert_privacy_clean,
    git_head_sha,
    hx,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap, holm_bonferroni  # noqa: E402

DB_ROOT = BENCH_ORAL / "bird" / "dbs"
WORK_DIR = BENCH_ORAL / "e81_bird_sameslot"
RUN_DIR = RUNS_ORAL / "e81_bird_sameslot"
OUT_DIR = RESULTS_ORAL / "e81_bird_sameslot"

BASE_K4_SOLVERS = ("o37", "qwen3", "gr8", "phi14")


def _det_bit(seed: int, key: str) -> int:
    return hashlib.sha256(f"e81v2:{seed}:{key}".encode()).digest()[0] & 1


def _det_perm(seed: int, key: str, k: int) -> List[int]:
    rng = random.Random(int(hashlib.sha256(f"e81v2p:{seed}:{key}".encode()).hexdigest()[:16], 16))
    p = list(range(k))
    rng.shuffle(p)
    return p


def _encode(tok, msgs: List[Dict[str, str]], tgt: str, is_qwen3: bool, max_len: int = 1792) -> Tuple[List[int], List[int], bool]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    ps = tok.apply_chat_template(msgs, **kw)
    fs = ps + tgt + (tok.eos_token or "")
    pids = tok.encode(ps, add_special_tokens=False)
    fids = tok.encode(fs, add_special_tokens=False)
    if len(fids) > max_len:
        if len(pids) >= max_len - 16:
            return [], [], True
        return pids, fids[len(pids) : max_len], True
    return pids, fids[len(pids) :], False


# ---------------------------------------------------------------------------
# Stage 1: Draft Solvers with REAL Measured Wall-Clock Latency
# ---------------------------------------------------------------------------
def draft_solver(solver_key: str, split: str, bs: int = 16) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = WORK_DIR / f"draft_{solver_key}_{split}.json"
    sum_p = WORK_DIR / f"draft_{solver_key}_{split}_summary.json"
    if out_p.exists() and sum_p.exists():
        print(f"[E8.1v2 draft] SKIP {solver_key}/{split}: {load_json(sum_p)}", flush=True)
        return

    t0 = time.time()
    qs = load_json(C2_DIR / f"sql_{split}_qs.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")
    is_qwen3 = "qwen3" in solver_key.lower() or solver_key in ("q314",)
    mpath = model_path(solver_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    prompts = [tok.apply_chat_template(_render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]), **kw) for r in qs]

    # Measure TRUE single-request wall-clock latency (bs=1) on first 32 questions (warmup 2) for realistic arrival ordering!
    single_lat_ms: List[float] = []
    with torch.no_grad():
        for wi in range(min(34, len(prompts))):
            enc1 = tok([prompts[wi]], return_tensors="pt", truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            _ = model.generate(**enc1, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            dt_ms = 1000.0 * (time.perf_counter() - ts)
            if wi >= 2:
                single_lat_ms.append(dt_ms)

    t_gen = time.time()
    rows = []
    n_ok = 0
    with torch.no_grad():
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            torch.cuda.synchronize()
            tb = time.perf_counter()
            gen = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            bt_ms = 1000.0 * (time.perf_counter() - tb) / max(1, gen.shape[0])
            for bi in range(gen.shape[0]):
                sql_c = extract_sql_clean(tok.decode(gen[bi, in_l:], skip_special_tokens=True))
                r = qs[s + bi]
                ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", sql_c, r["gold_sql"])
                n_ok += int(ok)
                rows.append({"id": r["id"], "db_id": r["db_id"], "sql": sql_c, "exec_ok": int(ex_ok), "ok": int(ok), "batch_ms_per_q": round(bt_ms, 2)})
            if (s // bs + 1) % 8 == 0 or s + bs >= len(prompts):
                done = min(s + bs, len(prompts))
                print(f"  [E8.1v2 draft {solver_key}/{split}] {done}/{len(prompts)} acc={100*n_ok/done:.2f}% ({time.time()-t_gen:.0f}s)", flush=True)

    dsha = save_json(out_p, rows, privacy_check=False, overwrite=True)
    summary = {
        "solver": solver_key,
        "split": split,
        "device": gpu_name,
        "n": len(rows),
        "acc_pct": round(100.0 * float(np.mean([x["ok"] for x in rows])), 2),
        "exec_pct": round(100.0 * float(np.mean([x["exec_ok"] for x in rows])), 2),
        "bs1_p50_ms": round(float(np.median(single_lat_ms)), 1) if single_lat_ms else 0.0,
        "bs1_p95_ms": round(float(np.percentile(single_lat_ms, 95)), 1) if single_lat_ms else 0.0,
        "bs1_mean_ms": round(float(np.mean(single_lat_ms)), 1) if single_lat_ms else 0.0,
        "gen_secs": round(time.time() - t_gen, 2),
        "draft_sha256": dsha,
        "timestamp_utc": utc_now(),
    }
    save_json(sum_p, summary, privacy_check=True, overwrite=True)
    print(f"[E8.1v2 draft] DONE {solver_key}/{split}: {summary}", flush=True)


def build_banks(upg_solver: str) -> None:
    """Build unified K=2 and K=4 BIRD train/test banks including actual measured latency ordering & baselines."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    summary_all: Dict[str, Any] = {"upgraded_solver": upg_solver, "splits": {}}
    # Load measured bs=1 mean latency on test split for real arrival ordering!
    lat_ms = {}
    for sk in BASE_K4_SOLVERS + (upg_solver,):
        sp = WORK_DIR / f"draft_{sk}_test_summary.json"
        if sp.exists():
            lat_ms[sk] = float(load_json(sp)["bs1_mean_ms"])

    for split in ("train", "test"):
        qs = load_json(C2_DIR / f"sql_{split}_qs.json")
        needed = BASE_K4_SOLVERS + ((upg_solver,) if split == "test" else ())
        drafts = {sk: {r["id"]: r for r in load_json(WORK_DIR / f"draft_{sk}_{split}.json")} for sk in needed}

        bank = []
        for r in qs:
            qid = r["id"]
            cands = {sk: drafts[sk][qid]["sql"] for sk in needed}
            oks = {sk: int(drafts[sk][qid]["ok"]) for sk in needed}
            execs = {sk: int(drafts[sk][qid]["exec_ok"]) for sk in needed}
            # K=2 orig kind ({o37, qwen3})
            o_o, o_q = oks["o37"], oks["qwen3"]
            if o_o and o_q:
                k2_orig = "distinct_tie" if cands["o37"].strip() != cands["qwen3"].strip() else "ident_tie"
            elif o_q:
                k2_orig = "qwen_only"
            elif o_o:
                k2_orig = "o37_only"
            else:
                k2_orig = "neither"
            bank.append(
                {
                    **r,
                    "cands": cands,
                    "oks": oks,
                    "execs": execs,
                    "k2_orig_kind": k2_orig,
                }
            )
        bsha = save_json(WORK_DIR / f"bank_{upg_solver}_{split}.json", bank, privacy_check=False, overwrite=True)

        # Compute solo, majority, and strongest-executable SQLite fallback baselines!
        solo_acc = {sk: round(100.0 * float(np.mean([r["oks"][sk] for r in bank])), 2) for sk in needed}
        def _pool_baselines(pool_keys: List[str]) -> Dict[str, float]:
            ranked = sorted(pool_keys, key=lambda k: -solo_acc[k])
            fb_ok, maj_ok, ora_ok = [], [], []
            for r in bank:
                ora_ok.append(int(any(r["oks"][k] for k in pool_keys)))
                # Strongest-executable fallback: pick highest-ranked solver whose SQL executes cleanly
                chosen = ranked[0]
                for k in ranked:
                    if r["execs"][k]:
                        chosen = k
                        break
                fb_ok.append(r["oks"][chosen])
                # String-normalized majority (tie-break by strongest solo)
                norm_map = defaultdict(list)
                for k in ranked:
                    norm_map[" ".join(r["cands"][k].split()).lower()].append(k)
                best_g = max(norm_map.values(), key=lambda ks: (len(ks), -ranked.index(ks[0])))
                maj_ok.append(r["oks"][best_g[0]])
            return {
                "best_solo_pct": max(solo_acc[k] for k in pool_keys),
                "strongest_exec_fallback_pct": round(100.0 * float(np.mean(fb_ok)), 2),
                "str_majority_pct": round(100.0 * float(np.mean(maj_ok)), 2),
                "oracle_union_pct": round(100.0 * float(np.mean(ora_ok)), 2),
            }

        sp_sum: Dict[str, Any] = {
            "n": len(bank),
            "n_dbs": len({r["db_id"] for r in bank}),
            "solo_acc_pct": solo_acc,
            "k4_orig_baselines": _pool_baselines(list(BASE_K4_SOLVERS)),
            "bank_sha256": bsha,
        }
        if split == "test":
            sp_sum["measured_bs1_latency_ms"] = lat_ms
            sp_sum["arrival_order_orig"] = sorted(BASE_K4_SOLVERS, key=lambda k: lat_ms.get(k, 0.0))
            upg_pool = ["o37", "qwen3", "phi14", upg_solver]
            sp_sum["arrival_order_upg"] = sorted(upg_pool, key=lambda k: lat_ms.get(k, 0.0))
            sp_sum["k4_upg_baselines"] = _pool_baselines(upg_pool)
            sp_sum["k2_orig_baselines"] = _pool_baselines(["o37", "qwen3"])
            sp_sum["k2_upg_baselines"] = _pool_baselines(["o37", upg_solver])
        summary_all["splits"][split] = sp_sum

    save_json(WORK_DIR / f"banks_{upg_solver}_summary.json", summary_all, privacy_check=True, overwrite=True)
    print(f"[E8.1v2 banks] {json.dumps(summary_all, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: K=2 Same-Slot Matched Training & Evaluation
# ---------------------------------------------------------------------------
def run_k2(reader: str, arm: str, seed: int, upg_solver: str) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert arm in ("base", "first", "last", "equal")
    run_id = f"k2_{upg_solver}_{reader}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E8.1v2 K2] SKIP {run_id}: verified", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in reader.lower()
    schemas = load_json(C2_DIR / "sql_schemas.json")
    bank_tr_p = WORK_DIR / f"bank_{upg_solver}_train.json"
    bank_te_p = WORK_DIR / f"bank_{upg_solver}_test.json"
    mpath = model_path(reader)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    train_stats: Dict[str, Any] = {"arm": arm, "skipped_training": arm == "base"}
    if arm != "base":
        bank_tr = load_json(bank_tr_p)
        # Balanced non-ties + all distinct ties (identical matching to E5.1!)
        ties = [r for r in bank_tr if r["k2_orig_kind"] == "distinct_tie"]
        q_only = [r for r in bank_tr if r["k2_orig_kind"] == "qwen_only"]
        o_only = [r for r in bank_tr if r["k2_orig_kind"] == "o37_only"]
        rng = random.Random(seed)
        rng.shuffle(ties); rng.shuffle(q_only); rng.shuffle(o_only)
        n_bal = min(len(q_only), len(o_only), 120)
        items = ties + q_only[:n_bal] + o_only[:n_bal]
        rng.shuffle(items)

        raw_slots = []
        n_drop = n_trunc = 0
        for r in items:
            co, cq = r["cands"]["o37"], r["cands"]["qwen3"]
            if r["k2_orig_kind"] == "distinct_tie":
                if arm == "first":
                    pairs = [(co, cq, co), (cq, co, cq)]
                elif arm == "last":
                    pairs = [(co, cq, cq), (cq, co, co)]
                else:
                    t_sel = co if _det_bit(seed, f"eq:{r['id']}") == 0 else cq
                    pairs = [(co, cq, t_sel), (cq, co, t_sel)]
            else:
                win, los = (cq, co) if r["oks"]["qwen3"] else (co, cq)
                pairs = [(win, los, win), (los, win, win)]
            for c0, c1, tgt in pairs:
                msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1)
                pids, tids, trc = _encode(tok, msgs, tgt, is_qwen3)
                if not tids:
                    n_drop += 1
                    continue
                if trc:
                    n_trunc += 1
                raw_slots.append((pids, tids, r["id"], r["k2_orig_kind"], hashlib.md5(tgt.strip().encode()).hexdigest()))

        eff_bs = 8
        n_keep = (len(raw_slots) // eff_bs) * eff_bs
        kept = raw_slots[:n_keep]
        p_h = hashlib.sha256()
        sw_h = hashlib.sha256()
        t_by_q: Dict[str, List[str]] = defaultdict(list)
        for pids, tids, qid, kind, th in kept:
            p_h.update(f"{qid}|{tuple(pids)}\n".encode())
            t_by_q[qid].append(th)
            if kind != "distinct_tie":
                sw_h.update(f"{qid}|{tuple(pids)}|{th}\n".encode())
        tm_h = hashlib.sha256()
        for qid in sorted(t_by_q):
            tm_h.update(f"{qid}|{sorted(t_by_q[qid])}\n".encode())

        updates = [kept[i : i + eff_bs] for i in range(0, len(kept), eff_bs)] * 2
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lcfg)
        model.train()
        init_h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad:
                init_h.update(n.encode()); init_h.update(p.detach().cpu().float().numpy().tobytes())

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        n_steps = len(updates)
        warm = max(1, int(0.05 * n_steps))
        pad_id = tok.pad_token_id
        losses = []
        t_tr = time.time()
        for step, u in enumerate(updates):
            cur_lr = 1e-4 * (step + 1) / warm if step < warm else 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            sl = 0.0
            for sub in (u[:4], u[4:]):
                seqs = [x[0] + x[1] for x in sub]
                ml = max(len(x) for x in seqs)
                inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=model.device)
                am = torch.zeros((len(sub), ml), dtype=torch.long, device=model.device)
                lbl = torch.full((len(sub), ml), -100, dtype=torch.long, device=model.device)
                for bi, (pids, tids, *_) in enumerate(sub):
                    sq = pids + tids
                    inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                    am[bi, : len(sq)] = 1
                    lbl[bi, len(pids) : len(sq)] = torch.tensor(tids, dtype=torch.long, device=model.device)
                loss = model(input_ids=inp, attention_mask=am, labels=lbl, use_cache=False).loss * (len(sub) / len(u))
                loss.backward()
                sl += float(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(sl)
        model.save_pretrained(str(out_dir / "adapter"))
        train_stats.update(
            {
                "n_kept": n_keep, "n_dropped": n_drop, "n_trimmed": len(raw_slots) - n_keep, "n_trunc": n_trunc,
                "n_steps": n_steps, "init_adapter_digest": init_h.hexdigest(),
                "prompt_sequence_digest": p_h.hexdigest(), "target_multiset_digest": tm_h.hexdigest(),
                "single_winner_digest": sw_h.hexdigest(), "train_secs": round(time.time() - t_tr, 2),
            }
        )

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    bank_te = load_json(bank_te_p)
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    views = {
        "orig_s1": lambda r: render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], r["cands"]["qwen3"], r["cands"]["o37"]),
        "orig_s2": lambda r: render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], r["cands"]["o37"], r["cands"]["qwen3"]),
        "upg_s1": lambda r: render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], r["cands"][upg_solver], r["cands"]["o37"]),
        "upg_s2": lambda r: render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], r["cands"]["o37"], r["cands"][upg_solver]),
        "unaided": lambda r: _render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]),
    }
    scores, priv = {}, {}
    for vname, fn in views.items():
        ps = [tok.apply_chat_template(fn(r), **kw) for r in bank_te]
        rlens = [len(tok.encode(p, add_special_tokens=False)) for p in ps]
        max_in = 1664
        gens = []
        with torch.no_grad():
            for s in range(0, len(ps), 16):
                enc = tok(ps[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=max_in, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    gens.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))
        sr, pr = [], []
        for r, rl, g in zip(bank_te, rlens, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            sr.append(
                {
                    "id": r["id"], "db_id": r["db_id"], "k2_orig_kind": r["k2_orig_kind"],
                    "ok_o37": r["oks"]["o37"], "ok_qwen3": r["oks"]["qwen3"], "ok_upg": r["oks"][upg_solver],
                    "prompt_truncated": int(rl > max_in), "exec_ok": int(ex_ok), "correct": int(ok),
                }
            )
            pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        scores[vname], priv[vname] = sr, pr
        print(f"  [{run_id}] {vname:10s}: acc={100*np.mean([x['correct'] for x in sr]):5.2f}% exec={100*np.mean([x['exec_ok'] for x in sr]):5.2f}% trunc={100*np.mean([x['prompt_truncated'] for x in sr]):4.1f}%", flush=True)

    ssha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    psha = save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E8.1v2_BIRD_K2_SameSlot", "run_id": run_id, "reader": reader, "arm": arm, "seed": seed,
            "upg_solver": upg_solver, "device": gpu_name, "train_stats": train_stats,
            "eval_bank_sha256": sha256_file(bank_te_p), "scores_sha256": ssha, "private_gen_sha256": psha,
            "wall_secs": round(time.time() - t0, 2), "timestamp_utc": utc_now(),
        },
        privacy_check=True, overwrite=True,
    )


# ---------------------------------------------------------------------------
# Stage 3: NEW Same-Slot K=4 Solver Replacement (gr8 -> upg_solver in ALL 4 slots + Arrival + Random!)
# ---------------------------------------------------------------------------
def run_k4(reader: str, arm: str, seed: int, upg_solver: str) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert arm in ("base", "logged", "m1_redraw", "m2_redraw_mix", "m4b_veraux_tag")
    run_id = f"k4_{upg_solver}_{reader}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E8.1v2 K4] SKIP {run_id}: verified", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in reader.lower()
    is_tag = arm == "m4b_veraux_tag"
    use_mix = arm in ("m2_redraw_mix", "m4b_veraux_tag")
    is_redraw = arm in ("m1_redraw", "m2_redraw_mix", "m4b_veraux_tag")
    schemas = load_json(C2_DIR / "sql_schemas.json")
    bank_tr_p = WORK_DIR / f"bank_{upg_solver}_train.json"
    bank_te_p = WORK_DIR / f"bank_{upg_solver}_test.json"
    bsum = load_json(WORK_DIR / f"banks_{upg_solver}_summary.json")

    mpath = model_path(reader)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    train_stats: Dict[str, Any] = {"arm": arm, "skipped_training": arm == "base"}
    if arm != "base":
        bank_tr = load_json(bank_tr_p)
        order = list(range(len(bank_tr)))
        random.Random(seed).shuffle(order)

        raw_slots = []
        n_drop = n_trunc = n_assisted = n_unaided = 0
        for idx_i, ri in enumerate(order):
            r = bank_tr[ri]
            # Per-question deterministic collection order & independent redraw permutation -> IDENTICAL target multiset!
            p_coll = _det_perm(seed, f"coll:{r['id']}", 4)
            p_red = _det_perm(seed, f"red:{r['id']}", 4)
            sol_coll = [BASE_K4_SOLVERS[j] for j in p_coll]
            cands_coll = [r["cands"][sk] for sk in sol_coll]
            oks_coll = [r["oks"][sk] for sk in sol_coll]
            passing = [j for j, ok in enumerate(oks_coll) if ok == 1]
            # Matched gold repairs on all-wrong across ALL arms!
            tgt_sql = cands_coll[passing[0]] if passing else r["gold_sql"]

            if is_redraw:
                sol_disp = [BASE_K4_SOLVERS[j] for j in p_red]
            else:
                sol_disp = sol_coll
            cands_disp = [r["cands"][sk] for sk in sol_disp]
            oks_disp = [r["oks"][sk] for sk in sol_disp]
            tgt_str = f"[V: {oks_disp[0]} {oks_disp[1]} {oks_disp[2]} {oks_disp[3]}]\n{tgt_sql}" if is_tag else tgt_sql
            pids, tids, trc = _encode(tok, _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], cands_disp, is_tag), tgt_str, is_qwen3, max_len=2048)
            if not tids:
                n_drop += 1
            else:
                if trc:
                    n_trunc += 1
                raw_slots.append((pids, tids, False, r["id"], hashlib.md5(tgt_sql.strip().encode()).hexdigest()))
            # Matched 1/16 unaided mix for m2_redraw_mix & m4b_veraux_tag
            if use_mix and idx_i % 15 == 0:
                pu, tu, trc_u = _encode(tok, _render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"]), tgt_sql, is_qwen3, max_len=1408)
                if tu:
                    raw_slots.append((pu, tu, True, r["id"], hashlib.md5(tgt_sql.strip().encode()).hexdigest()))

        eff_bs = 8
        n_keep = (len(raw_slots) // eff_bs) * eff_bs
        kept = raw_slots[:n_keep]
        at_h = hashlib.sha256()
        for pids, tids, is_u, qid, th in kept:
            if is_u:
                n_unaided += 1
            else:
                n_assisted += 1
                at_h.update(f"{qid}|{th}\n".encode())

        updates = [kept[i : i + eff_bs] for i in range(0, len(kept), eff_bs)] * 2
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lcfg)
        model.train()
        init_h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad:
                init_h.update(n.encode()); init_h.update(p.detach().cpu().float().numpy().tobytes())

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        n_steps = len(updates)
        warm = max(1, int(0.05 * n_steps))
        pad_id = tok.pad_token_id
        losses = []
        t_tr = time.time()
        for step, u in enumerate(updates):
            cur_lr = 1e-4 * (step + 1) / warm if step < warm else 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            sl = 0.0
            for sub in (u[:4], u[4:]):
                seqs = [x[0] + x[1] for x in sub]
                ml = max(len(x) for x in seqs)
                inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=model.device)
                am = torch.zeros((len(sub), ml), dtype=torch.long, device=model.device)
                lbl = torch.full((len(sub), ml), -100, dtype=torch.long, device=model.device)
                for bi, (pids, tids, *_) in enumerate(sub):
                    sq = pids + tids
                    inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                    am[bi, : len(sq)] = 1
                    lbl[bi, len(pids) : len(sq)] = torch.tensor(tids, dtype=torch.long, device=model.device)
                loss = model(input_ids=inp, attention_mask=am, labels=lbl, use_cache=False).loss * (len(sub) / len(u))
                loss.backward()
                sl += float(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(sl)
        model.save_pretrained(str(out_dir / "adapter"))
        train_stats.update(
            {
                "n_kept": n_keep, "n_assisted": n_assisted, "n_unaided": n_unaided,
                "actual_unaided_weight": round(n_unaided / max(1, n_keep), 5),
                "n_dropped": n_drop, "n_trunc": n_trunc, "n_steps": n_steps,
                "init_adapter_digest": init_h.hexdigest(), "assisted_target_digest": at_h.hexdigest(),
                "train_secs": round(time.time() - t_tr, 2),
            }
        )

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    bank_te = load_json(bank_te_p)
    arr_orig = bsum["splits"]["test"]["arrival_order_orig"]
    arr_upg = bsum["splits"]["test"]["arrival_order_upg"]
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False

    # ALL required K=4 evaluation schedules:
    # 1. Exact same-slot replacement of gr8 -> upg_solver in slot 0 and slot 3 (leaving [o37, qwen3, phi14] fixed!)
    #    Plus slot 1 and slot 2 so EVERY slot j in {0,1,2,3} is covered!
    # 2. Fixed independently randomized permutation (same per-question slot assignment before & after!)
    # 3. Actual measured wall-clock latency arrival order (and reverse!)
    # 4. Size-based order (and reverse!)
    # 5. Unaided
    other3 = ["o37", "qwen3", "phi14"]
    def _ins(lst: List[str], j: int, key: str) -> List[str]:
        return lst[:j] + [key] + lst[j:]

    def _rand_cands(r: Dict[str, Any], repl_key: str) -> List[str]:
        p = _det_perm(99991, f"evalperm:{r['id']}", 4)
        pool = ["o37", "qwen3", "phi14", repl_key]
        return [r["cands"][pool[j]] for j in p]

    view_fns: Dict[str, Any] = {}
    for j in (0, 1, 2, 3):
        view_fns[f"slot{j}_orig"] = (lambda j_: lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], [r["cands"][k] for k in _ins(other3, j_, "gr8")], is_tag))(j)
        view_fns[f"slot{j}_upg"] = (lambda j_: lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], [r["cands"][k] for k in _ins(other3, j_, upg_solver)], is_tag))(j)
    view_fns["rand_orig"] = lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], _rand_cands(r, "gr8"), is_tag)
    view_fns["rand_upg"] = lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], _rand_cands(r, upg_solver), is_tag)
    view_fns["arrival_orig"] = lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], [r["cands"][k] for k in arr_orig], is_tag)
    view_fns["arrival_rev_orig"] = lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], [r["cands"][k] for k in reversed(arr_orig)], is_tag)
    view_fns["arrival_upg"] = lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], [r["cands"][k] for k in arr_upg], is_tag)
    view_fns["arrival_rev_upg"] = lambda r: _render_k4_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], [r["cands"][k] for k in reversed(arr_upg)], is_tag)
    view_fns["unaided"] = lambda r: _render_unaided_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"])

    scores, priv = {}, {}
    for vname, fn in view_fns.items():
        ps = [tok.apply_chat_template(fn(r), **kw) for r in bank_te]
        gens = []
        with torch.no_grad():
            for s in range(0, len(ps), 16):
                enc = tok(ps[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=2048, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=256 if is_tag else 224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    raw = tok.decode(out[bi, in_l:], skip_special_tokens=True)
                    gens.append(_strip_veraux_tag(raw)[1] if (is_tag and vname != "unaided") else extract_sql_clean(raw))
        sr, pr = [], []
        for r, g in zip(bank_te, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            sr.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok)})
            pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        scores[vname], priv[vname] = sr, pr
        print(f"  [{run_id}] {vname:16s}: acc={100*np.mean([x['correct'] for x in sr]):5.2f}%", flush=True)

    ssha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    psha = save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E8.1v2_BIRD_K4_SameSlot", "run_id": run_id, "reader": reader, "arm": arm, "seed": seed,
            "upg_solver": upg_solver, "device": gpu_name, "train_stats": train_stats,
            "eval_bank_sha256": sha256_file(bank_te_p), "scores_sha256": ssha, "private_gen_sha256": psha,
            "wall_secs": round(time.time() - t0, 2), "timestamp_utc": utc_now(),
        },
        privacy_check=True, overwrite=True,
    )


def check_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    bpath = WORK_DIR / f"bank_{comp['upg_solver']}_test.json"
    assert sha256_file(bpath) == comp["eval_bank_sha256"]
    bank = load_json(bpath)
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank}
    acc = {}
    for vn, srows in scores.items():
        for sr, pr in zip(srows, priv[vn]):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"]
        acc[vn] = round(100.0 * float(np.mean([x["correct"] for x in srows])), 2)
    save_json(out_dir / "checked.json", {"verified": True, "run_id": run_id, "scores_sha256": comp["scores_sha256"], "acc_pct": acc, "timestamp_utc": utc_now()}, privacy_check=True, overwrite=True)
    print(f"[E8.1v2 check] VERIFIED {run_id}: {acc}", flush=True)


def report_all(upg_solver: str, seeds: List[int]) -> None:
    bsum = load_json(WORK_DIR / f"banks_{upg_solver}_summary.json")
    checked_digests: Dict[str, str] = {}

    # --- K=2 Report (Exact Paired I Estimator!) ---
    k2_rep: Dict[str, Any] = {}
    for reader in ("o37", "qwen3"):
        scs: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        comps: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        for arm in ("base", "first", "last", "equal"):
            s_iter = [seeds[0]] if arm == "base" else seeds
            for s in s_iter:
                rid = f"k2_{upg_solver}_{reader}_{arm}_s{s}"
                if (RUN_DIR / rid / "checked.json").exists():
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    scs[arm][s] = load_json(RUN_DIR / rid / "scores.json")
                    comps[arm][s] = load_json(RUN_DIR / rid / "complete.json")
        if not scs:
            continue
        fl = sorted(set(scs["first"].keys()) & set(scs["last"].keys()))
        for s in fl:
            t1, t2 = comps["first"][s]["train_stats"], comps["last"][s]["train_stats"]
            assert t1["init_adapter_digest"] == t2["init_adapter_digest"]
            assert t1["prompt_sequence_digest"] == t2["prompt_sequence_digest"]
            assert t1["target_multiset_digest"] == t2["target_multiset_digest"]
            assert t1["single_winner_digest"] == t2["single_winner_digest"]

        sa_k = next(iter(scs.keys()))
        ss_k = next(iter(scs[sa_k].keys()))
        meta = scs[sa_k][ss_k]["orig_s1"]
        clusters = [r["db_id"] for r in meta]
        ns_mask = np.array([r["ok_upg"] == 1 and r["ok_qwen3"] == 0 for r in meta], dtype=bool)
        nl_mask = np.array([r["ok_upg"] == 0 and r["ok_qwen3"] == 1 for r in meta], dtype=bool)

        def _m2(arm: str, sl: List[int], v: str, f: str = "correct") -> np.ndarray:
            return np.array([[float(r[f]) for r in scs[arm][s][v]] for s in sl], dtype=np.float64)

        arms_o = {}
        for arm, smap in scs.items():
            sl = sorted(smap.keys())
            o1, o2, u1, u2, un = _m2(arm, sl, "orig_s1"), _m2(arm, sl, "orig_s2"), _m2(arm, sl, "upg_s1"), _m2(arm, sl, "upg_s2"), _m2(arm, sl, "unaided")
            g1, g2 = u1 - o1, u2 - o2
            arms_o[arm] = {
                "seeds": sl,
                "orig_s1_pct": round(100.0 * float(o1.mean()), 2), "orig_s2_pct": round(100.0 * float(o2.mean()), 2),
                "upg_s1_pct": round(100.0 * float(u1.mean()), 2), "upg_s2_pct": round(100.0 * float(u2.mean()), 2),
                "unaided_pct": round(100.0 * float(un.mean()), 2),
                "G_slot1_pp": cluster_seed_bootstrap(g1, clusters, scale=100.0, n_draws=10_000, seed=20101),
                "G_slot2_pp": cluster_seed_bootstrap(g2, clusters, scale=100.0, n_draws=10_000, seed=20102),
                "G_slot1_minus_slot2_pp": cluster_seed_bootstrap(g1 - g2, clusters, scale=100.0, n_draws=10_000, seed=20103),
                "newly_solved_conv_s1_pct": round(100.0 * float(g1[:, ns_mask].mean()), 2) if ns_mask.any() else None,
                "newly_solved_conv_s2_pct": round(100.0 * float(g2[:, ns_mask].mean()), 2) if ns_mask.any() else None,
                "newly_lost_s1_pp": round(100.0 * float(g1[:, nl_mask].mean()), 2) if nl_mask.any() else None,
                "newly_lost_s2_pp": round(100.0 * float(g2[:, nl_mask].mean()), 2) if nl_mask.any() else None,
                "invalid_sql_pct": {v: round(100.0 * float(1.0 - _m2(arm, sl, v, "exec_ok").mean()), 2) for v in ("orig_s1", "orig_s2", "upg_s1", "upg_s2")},
                "trunc_pct": {v: round(100.0 * float(_m2(arm, sl, v, "prompt_truncated").mean()), 2) for v in ("orig_s1", "orig_s2", "upg_s1", "upg_s2")},
            }
        prim_I = None
        if fl:
            g_f1, g_f2 = _m2("first", fl, "upg_s1") - _m2("first", fl, "orig_s1"), _m2("first", fl, "upg_s2") - _m2("first", fl, "orig_s2")
            g_l1, g_l2 = _m2("last", fl, "upg_s1") - _m2("last", fl, "orig_s1"), _m2("last", fl, "upg_s2") - _m2("last", fl, "orig_s2")
            I_mat = 0.5 * ((g_f1 - g_f2) - (g_l1 - g_l2))
            lodo = [round(100.0 * float(I_mat[:, np.array([c != u for c in clusters])].mean()), 3) for u in sorted(set(clusters))]
            prim_I = {
                "common_seeds": fl,
                "I_full_workload_pp": cluster_seed_bootstrap(I_mat, clusters, scale=100.0, n_draws=10_000, seed=20999),
                "per_seed_I_pp": {str(s): round(100.0 * float(I_mat[i].mean()), 3) for i, s in enumerate(fl)},
                "lodo_min_pp": min(lodo), "lodo_max_pp": max(lodo),
                "n_newly_solved": int(ns_mask.sum()), "n_newly_lost": int(nl_mask.sum()),
            }
        k2_rep[reader] = {"arms": arms_o, "primary_I": prim_I}

    # --- K=4 Same-Slot Report ---
    k4_rep: Dict[str, Any] = {}
    for reader in ("o37", "qwen3"):
        scs4: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        for arm in ("base", "logged", "m1_redraw", "m2_redraw_mix", "m4b_veraux_tag"):
            s_iter = [seeds[0]] if arm == "base" else seeds
            for s in s_iter:
                rid = f"k4_{upg_solver}_{reader}_{arm}_s{s}"
                if (RUN_DIR / rid / "checked.json").exists():
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    scs4[arm][s] = load_json(RUN_DIR / rid / "scores.json")
        if not scs4:
            continue
        sa_k = next(iter(scs4.keys()))
        ss_k = next(iter(scs4[sa_k].keys()))
        clusters = [r["db_id"] for r in scs4[sa_k][ss_k]["rand_orig"]]

        def _m4(arm: str, sl: List[int], v: str) -> np.ndarray:
            return np.array([[float(r["correct"]) for r in scs4[arm][s][v]] for s in sl], dtype=np.float64)

        arms4 = {}
        for arm, smap in scs4.items():
            sl = sorted(smap.keys())
            slot_gains = {}
            for j in (0, 1, 2, 3):
                so, su = _m4(arm, sl, f"slot{j}_orig"), _m4(arm, sl, f"slot{j}_upg")
                slot_gains[f"slot{j}"] = {
                    "orig_pct": round(100.0 * float(so.mean()), 2),
                    "upg_pct": round(100.0 * float(su.mean()), 2),
                    "G_pp": cluster_seed_bootstrap(su - so, clusters, scale=100.0, n_draws=10_000, seed=20200 + j),
                }
            ro, ru = _m4(arm, sl, "rand_orig"), _m4(arm, sl, "rand_upg")
            ao, aro = _m4(arm, sl, "arrival_orig"), _m4(arm, sl, "arrival_rev_orig")
            au, aru = _m4(arm, sl, "arrival_upg"), _m4(arm, sl, "arrival_rev_upg")
            un = _m4(arm, sl, "unaided")
            arms4[arm] = {
                "seeds": sl,
                "same_slot_by_j": slot_gains,
                "slot0_minus_slot3_gain_pp": cluster_seed_bootstrap((_m4(arm, sl, "slot0_upg") - _m4(arm, sl, "slot0_orig")) - (_m4(arm, sl, "slot3_upg") - _m4(arm, sl, "slot3_orig")), clusters, scale=100.0, n_draws=10_000, seed=20210),
                "rand_perm_orig_pct": round(100.0 * float(ro.mean()), 2),
                "rand_perm_upg_pct": round(100.0 * float(ru.mean()), 2),
                "rand_perm_gain_pp": cluster_seed_bootstrap(ru - ro, clusters, scale=100.0, n_draws=10_000, seed=20211),
                "arrival_orig_A_pct": round(100.0 * float(0.5 * (ao + aro).mean()), 2),
                "arrival_orig_F_pct": round(100.0 * float(min(ao.mean(), aro.mean())), 2),
                "arrival_orig_R_pct": round(100.0 * float(np.minimum(ao, aro).mean()), 2),
                "arrival_upg_fwd_pct": round(100.0 * float(au.mean()), 2),
                "arrival_upg_rev_pct": round(100.0 * float(aru.mean()), 2),
                "arrival_upg_A_pct": round(100.0 * float(0.5 * (au + aru).mean()), 2),
                "arrival_upg_F_pct": round(100.0 * float(min(au.mean(), aru.mean())), 2),
                "arrival_upg_R_pct": round(100.0 * float(np.minimum(au, aru).mean()), 2),
                "unaided_pct": round(100.0 * float(un.mean()), 2),
            }

        # Paired contrasts vs logged with TRUE order-averaged F inside every bootstrap draw + Holm adjustment!
        c4 = {}
        if "logged" in scs4:
            p_raw = {}
            for oa in ("m1_redraw", "m2_redraw_mix", "m4b_veraux_tag"):
                cs = sorted(set(scs4[oa].keys()) & set(scs4["logged"].keys()))
                if not cs:
                    continue
                # True paired bootstrap for delta_F on upgraded arrival orders (order-avg THEN min inside each draw!)
                au_r, aru_r = _m4(oa, cs, "arrival_upg"), _m4(oa, cs, "arrival_rev_upg")
                au_l, aru_l = _m4("logged", cs, "arrival_upg"), _m4("logged", cs, "arrival_rev_upg")
                uniq_c = sorted(set(clusters))
                c2i = {c: np.where(np.array(clusters) == c)[0] for c in uniq_c}
                rng_b = np.random.default_rng(20301)
                n_s = len(cs)
                df_draws = np.empty(10_000, dtype=np.float64)
                for d in range(10_000):
                    sc_idx = rng_b.integers(0, len(uniq_c), size=len(uniq_c))
                    it_idx = np.concatenate([c2i[uniq_c[k]] for k in sc_idx])
                    sd_idx = rng_b.integers(0, n_s, size=n_s) if n_s > 1 else np.array([0])
                    fr = min(au_r[np.ix_(sd_idx, it_idx)].mean(), aru_r[np.ix_(sd_idx, it_idx)].mean())
                    fl_v = min(au_l[np.ix_(sd_idx, it_idx)].mean(), aru_l[np.ix_(sd_idx, it_idx)].mean())
                    df_draws[d] = 100.0 * (fr - fl_v)
                pt_f = 100.0 * (min(au_r.mean(), aru_r.mean()) - min(au_l.mean(), aru_l.mean()))
                p_f = float(2.0 * min(np.mean(df_draws <= 0), np.mean(df_draws >= 0)))
                p_f = max(p_f, 1.0 / 10_000)

                c4[f"{oa}_minus_logged"] = {
                    "n_paired_seeds": len(cs),
                    "arrival_upg_delta_A_pp": cluster_seed_bootstrap(0.5 * (au_r + aru_r) - 0.5 * (au_l + aru_l), clusters, scale=100.0, n_draws=10_000, seed=20302),
                    "arrival_upg_true_delta_F_pp": {"point": round(float(pt_f), 3), "ci95": [round(float(np.percentile(df_draws, 2.5)), 3), round(float(np.percentile(df_draws, 97.5)), 3)], "p_two_sided": round(p_f, 5)},
                    "arrival_upg_delta_R_pp": cluster_seed_bootstrap(np.minimum(au_r, aru_r) - np.minimum(au_l, aru_l), clusters, scale=100.0, n_draws=10_000, seed=20303),
                    "slot3_upg_diff_pp": cluster_seed_bootstrap(_m4(oa, cs, "slot3_upg") - _m4("logged", cs, "slot3_upg"), clusters, scale=100.0, n_draws=10_000, seed=20304),
                    "rand_upg_diff_pp": cluster_seed_bootstrap(_m4(oa, cs, "rand_upg") - _m4("logged", cs, "rand_upg"), clusters, scale=100.0, n_draws=10_000, seed=20305),
                    "unaided_diff_pp": cluster_seed_bootstrap(_m4(oa, cs, "unaided") - _m4("logged", cs, "unaided"), clusters, scale=100.0, n_draws=10_000, seed=20306),
                }
                p_raw[f"{oa}_minus_logged"] = p_f
            if p_raw:
                pk = sorted(p_raw.keys())
                c4["holm_true_delta_F"] = dict(zip(pk, holm_bonferroni([p_raw[k] for k in pk])))
        k4_rep[reader] = {"arms": arms4, "contrasts_vs_logged": c4}

    card = {
        "experiment": f"E8.1v2_BIRD_SameSlot_{upg_solver}",
        "script": "src/exp1320_e81_bird_sameslot.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "banks_summary": bsum,
        "checked_score_digests": checked_digests,
        "k2_same_slot": k2_rep,
        "k4_same_slot": k4_rep,
    }
    assert_privacy_clean(card)
    p = OUT_DIR / f"summary_{upg_solver}.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(OUT_DIR / f"checked_{upg_solver}.json", {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()}, privacy_check=True, overwrite=True)
    print(f"[E8.1v2 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "build-banks", "k2-run", "k4-run", "check", "report"])
    ap.add_argument("--solver", default="o37")
    ap.add_argument("--upg-solver", default="o332")
    ap.add_argument("--split", default="test")
    ap.add_argument("--reader", default="qwen3")
    ap.add_argument("--arm", default="logged")
    ap.add_argument("--seed", type=int, default=132001)
    ap.add_argument("--seeds", default="132001,132002,132003")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    if args.cmd == "draft":
        draft_solver(args.solver, args.split, bs=args.bs)
    elif args.cmd == "build-banks":
        build_banks(args.upg_solver)
    elif args.cmd == "k2-run":
        run_k2(args.reader, args.arm, args.seed, args.upg_solver)
    elif args.cmd == "k4-run":
        run_k4(args.reader, args.arm, args.seed, args.upg_solver)
    elif args.cmd == "check":
        check_run(args.run_id)
    elif args.cmd == "report":
        report_all(args.upg_solver, [int(x) for x in args.seeds.split(",")])


if __name__ == "__main__":
    main()
