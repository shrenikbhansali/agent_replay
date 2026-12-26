"""Wave 1 E1.5: Exact Counterfactual DPO Intervention on Real HuggingFaceH4/ultrafeedback_binarized
train_prefs Starting Directly from Released mistral-7b-sft-beta (zs).

Directly answers PAPER_V3_DIRECTION.md Priority #2 ("Close the public-data causal gap"):
- Uses the EXACT released SFT reference checkpoint `zs` (HuggingFaceH4/mistral-7b-sft-beta)
  and the EXACT released 61,135-row `train_prefs.parquet` (53,748 strict + 7,290 distinct ties).
- Precomputes exact frozen `zs` reference log-probabilities ONCE (`ref_logps.npz`) so all 4
  counterfactual arms share bit-for-bit identical reference logps, strict pairs, pair ordering,
  LoRA init, and optimizer steps per seed, while cutting training wall-time 2x!
- 4 Counterfactual Arms:
    1. `h4_released`  : exact released H4 orientation on the 7,290 distinct equal-score ties
    2. `h4_reversed`  : flip ONLY chosen <-> rejected on the 7,290 distinct equal-score ties
    3. `h4_random`    : deterministic per-pair 50/50 orientation on equal-score ties
    4. `h4_tie_aware` : exact symmetric 0.5/0.5 soft-target DPO loss on equal-score ties
- Precommitted Evaluation Suite:
    1. PRIMARY: `h4_test_actual_270` (all 270 actual distinct equal-score pairs in test_prefs.parquet)
    2. STRICT CONTROL: `h4_test_strict_1728` (all 1,728 strict-score pairs in test_prefs.parquet)
    3. SECONDARY: `p1_uf_ties_562` (562 reconstructed ties matching E1.3/E1.4)
    4. EXTERNAL: `p2_rb2` (RewardBench 2), `p2_arena_ties` (Arena 55k ties), `ifeval_256` (generation)
    + Zero-training `zs` (base) and `zd` (released zephyr-7b-beta) scored on the identical suite!

Strict two-stage provenance (`scores.json` + independent Stage-2 `checked.json`) and privacy check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from exp1304_h4_sp_retrain import grade_ifeval_row  # noqa: E402
from tiebench import (  # noqa: E402
    BENCH_ORAL,
    RESULTS_ORAL,
    RUNS_ORAL,
    assert_privacy_clean,
    git_head_sha,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap, holm_bonferroni  # noqa: E402

AC1231 = REPO / ".bench" / "ac1231"
H4_DIR = BENCH_ORAL / "h4"
E13_PANELS = BENCH_ORAL / "e13_panels"
E14_DATA = BENCH_ORAL / "e14_h4_sp"
WORK_DIR = BENCH_ORAL / "e15_zephyr_h4_dpo"
RUN_DIR = RUNS_ORAL / "e15_zephyr_h4_dpo"
OUT_DIR = RESULTS_ORAL / "e15_zephyr_h4_dpo"

ARMS = ("h4_released", "h4_reversed", "h4_random", "h4_tie_aware")
MAX_PROMPT_TOK = 512
MAX_TOTAL_TOK = 1024


def _det_bit(seed: int, key: str) -> int:
    return hashlib.sha256(f"{seed}:{key}".encode()).digest()[0] & 1


def _pair_to_ids(tok, user_txt: str, resp_txt: str) -> Tuple[List[int], List[int], bool]:
    """Encode (user_txt, resp_txt) using zs chat template; return (prompt_ids, resp_ids, truncated)."""
    prompt_s = tok.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
    pids = tok.encode(prompt_s, add_special_tokens=False)
    truncated = False
    if len(pids) > MAX_PROMPT_TOK:
        pids = pids[:MAX_PROMPT_TOK]
        truncated = True
    rids = tok.encode(resp_txt + (tok.eos_token or ""), add_special_tokens=False)
    rem = MAX_TOTAL_TOK - len(pids)
    if len(rids) > rem:
        rids = rids[: max(1, rem)]
        truncated = True
    return pids, rids, truncated


def _score_logp_batch(model, pad_id: int, pairs: List[Tuple[List[int], List[int]]], bs: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact (sum_lp, mean_lp) over response tokens (length-sorted + response-only lm_head for 5x speedup)."""
    import torch
    import torch.nn.functional as F

    n = len(pairs)
    sums = np.empty(n, dtype=np.float64)
    means = np.empty(n, dtype=np.float64)
    order = sorted(range(n), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    base_m = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    with torch.no_grad():
        for s in range(0, n, bs):
            idxs = order[s : s + bs]
            chunk = [pairs[i] for i in idxs]
            seqs = [p + r for p, r in chunk]
            ml = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=model.device)
            am = torch.zeros((len(seqs), ml), dtype=torch.long, device=model.device)
            for bi, sq in enumerate(seqs):
                inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                am[bi, : len(sq)] = 1
            hid = base_m.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[:, :-1, :]
            targets = inp[:, 1:]
            # Gather ONLY response positions into a single dense tensor -> 1 matmul through lm_head!
            h_list, t_list, rlens = [], [], []
            for bi, (p, r) in enumerate(chunk):
                st = len(p) - 1
                en = st + len(r)
                h_list.append(hid[bi, st:en])
                t_list.append(targets[bi, st:en])
                rlens.append(len(r))
            h_cat = torch.cat(h_list, dim=0)
            t_cat = torch.cat(t_list, dim=0)
            lg_cat = base_m.lm_head(h_cat).float()
            nll_cat = F.cross_entropy(lg_cat, t_cat, reduction="none")
            off = 0
            for bi, orig_i in enumerate(idxs):
                rl = rlens[bi]
                slp = -float(nll_cat[off : off + rl].sum().item())
                sums[orig_i] = slp
                means[orig_i] = slp / max(1, rl)
                off += rl
    return sums, means


def prep_cache() -> None:
    """Build deterministic tokenized train/test preference caches & precompute exact frozen zs ref logps."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    man_p = WORK_DIR / "manifest.json"
    if man_p.exists() and (WORK_DIR / "ref_logps.npz").exists():
        print(f"[E1.5 prep] Cache already exists: {load_json(man_p)}", flush=True)
        return

    t0 = time.time()
    mpath = model_path("zs")
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # 1. Process train_prefs.parquet
    tr = pq.read_table(H4_DIR / "train_prefs.parquet")
    pids_col = tr["prompt_id"].to_pylist()
    ch_col = tr["chosen"].to_pylist()
    rj_col = tr["rejected"].to_pylist()
    sc_col = tr["score_chosen"].to_pylist()
    sr_col = tr["score_rejected"].to_pylist()

    # Also index raw UltraFeedback instructions to reconcile 7,290 raw distinct vs 7,289 aligned ties
    import gzip

    by_instr: Dict[str, Any] = {}
    raw_loaded = False
    raw_files = ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]
    if all((AC1231 / f"{fn}.jsonl.gz").exists() for fn in raw_files):
        raw_loaded = True
        for fn in raw_files:
            with gzip.open(AC1231 / f"{fn}.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    instr = r["instruction"]
                    by_instr[instr] = None if instr in by_instr else fn

    def _norm(s: str) -> str:
        return " ".join(s.strip().split())

    train_rows = []
    n_eq_total = 0
    n_ident_ties_strip = 0
    n_ident_ties_norm_only = 0
    n_ties_raw_aligned = 0
    n_ties_raw_unaligned = 0
    n_strict = 0
    n_ties = 0
    n_trunc = 0
    n_dropped = 0
    strict_hash = hashlib.sha256()
    tie_unord_hash = hashlib.sha256()

    for idx in range(tr.num_rows):
        u_txt = ch_col[idx][0]["content"]
        c_txt = ch_col[idx][1]["content"]
        r_txt = rj_col[idx][1]["content"]
        sc, sr = float(sc_col[idx]), float(sr_col[idx])
        is_tie = abs(sc - sr) < 1e-9
        if is_tie:
            n_eq_total += 1
            if c_txt.strip() == r_txt.strip():
                n_ident_ties_strip += 1
                continue
            if _norm(c_txt) == _norm(r_txt):
                n_ident_ties_norm_only += 1
            if raw_loaded:
                if by_instr.get(u_txt) is not None:
                    n_ties_raw_aligned += 1
                else:
                    n_ties_raw_unaligned += 1
        p_ids, c_ids, tc = _pair_to_ids(tok, u_txt, c_txt)
        _, r_ids, trc = _pair_to_ids(tok, u_txt, r_txt)
        if not p_ids or not c_ids or not r_ids:
            n_dropped += 1
            continue
        if tc or trc:
            n_trunc += 1
        c_md5 = hashlib.md5(c_txt.encode()).hexdigest()
        r_md5 = hashlib.md5(r_txt.encode()).hexdigest()
        if is_tie:
            n_ties += 1
            a_s, b_s = sorted([c_txt.strip(), r_txt.strip()])
            pair_key = f"{pids_col[idx]}|{hashlib.md5(a_s.encode()).hexdigest()}|{hashlib.md5(b_s.encode()).hexdigest()}"
            tie_unord_hash.update((pair_key + "\n").encode())
        else:
            n_strict += 1
            pair_key = f"{pids_col[idx]}|{c_md5}|{r_md5}"
            strict_hash.update((pair_key + "\n").encode())
        train_rows.append(
            {
                "idx": idx,
                "prompt_id": str(pids_col[idx]),
                "is_tie": is_tie,
                "truncated": bool(tc or trc),
                "pair_key": pair_key,
                "score_c": sc,
                "score_r": sr,
                "p_ids": p_ids,
                "c_ids": c_ids,
                "r_ids": r_ids,
            }
        )

    # 2. Process test_prefs.parquet (270 actual distinct equal-score ties + 1,728 strict pairs!)
    te = pq.read_table(H4_DIR / "test_prefs.parquet")
    te_pids = te["prompt_id"].to_pylist()
    te_ch = te["chosen"].to_pylist()
    te_rj = te["rejected"].to_pylist()
    te_sc = te["score_chosen"].to_pylist()
    te_sr = te["score_rejected"].to_pylist()

    test_ties_270 = []
    test_strict_1728 = []
    for idx in range(te.num_rows):
        u_txt = te_ch[idx][0]["content"]
        c_txt = te_ch[idx][1]["content"]
        r_txt = te_rj[idx][1]["content"]
        sc, sr = float(te_sc[idx]), float(te_sr[idx])
        is_tie = abs(sc - sr) < 1e-9
        row = {
            "id": str(te_pids[idx]),
            "idx": idx,
            "score_c": sc,
            "score_r": sr,
            "len_c": len(c_txt),
            "len_r": len(r_txt),
            "prompt": u_txt,
            "chosen": c_txt,
            "rejected": r_txt,
        }
        if is_tie:
            if c_txt.strip() != r_txt.strip():
                test_ties_270.append(row)
        else:
            test_strict_1728.append(row)

    # Save private tokenized train cache + test splits
    save_json(WORK_DIR / "test_actual_ties_270.json", test_ties_270, privacy_check=False, overwrite=True)
    save_json(WORK_DIR / "test_strict_1728.json", test_strict_1728, privacy_check=False, overwrite=True)
    # Save tokenized train_rows compactly via jsonl
    tr_cache = WORK_DIR / "train_tokenized.jsonl"
    with tr_cache.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")

    # 3. Precompute exact frozen `zs` reference log-probabilities for ALL train pairs ONCE!
    print(f"[E1.5 prep] Scoring {len(train_rows)} pairs ({n_strict} strict, {n_ties} distinct ties) under frozen zs...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    c_pairs = [(r["p_ids"], r["c_ids"]) for r in train_rows]
    r_pairs = [(r["p_ids"], r["r_ids"]) for r in train_rows]
    ref_c_sum = np.empty(len(train_rows), dtype=np.float32)
    ref_r_sum = np.empty(len(train_rows), dtype=np.float32)
    chunk_sz = 4096
    for s in range(0, len(train_rows), chunk_sz):
        e = min(s + chunk_sz, len(train_rows))
        cs, _ = _score_logp_batch(model, tok.pad_token_id, c_pairs[s:e], bs=48)
        rs, _ = _score_logp_batch(model, tok.pad_token_id, r_pairs[s:e], bs=48)
        ref_c_sum[s:e] = cs.astype(np.float32)
        ref_r_sum[s:e] = rs.astype(np.float32)
        print(f"  [E1.5 prep] ref_logps {e}/{len(train_rows)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    np.savez(WORK_DIR / "ref_logps.npz", ref_c_sum=ref_c_sum, ref_r_sum=ref_r_sum)
    manifest = {
        "train_parquet_sha256": sha256_file(H4_DIR / "train_prefs.parquet"),
        "test_parquet_sha256": sha256_file(H4_DIR / "test_prefs.parquet"),
        "ref_logps_sha256": sha256_file(WORK_DIR / "ref_logps.npz"),
        "n_train_raw_rows": tr.num_rows,
        "n_train_equal_score_total": n_eq_total,
        "n_train_total_kept": len(train_rows),
        "n_train_strict": n_strict,
        "n_train_distinct_ties": n_ties,
        "n_train_ident_ties_excluded": n_ident_ties_strip,
        "n_train_whitespace_only_ties": n_ident_ties_norm_only,
        "n_train_ties_raw_uf_aligned": n_ties_raw_aligned if raw_loaded else None,
        "n_train_ties_raw_uf_unaligned": n_ties_raw_unaligned if raw_loaded else None,
        "n_train_truncated": n_trunc,
        "n_train_dropped": n_dropped,
        "n_test_actual_ties": len(test_ties_270),
        "n_test_strict": len(test_strict_1728),
        "strict_pairs_digest": strict_hash.hexdigest(),
        "tie_unordered_multiset_digest": tie_unord_hash.hexdigest(),
        "max_prompt_tok": MAX_PROMPT_TOK,
        "max_total_tok": MAX_TOTAL_TOK,
        "wall_secs": round(time.time() - t0, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(man_p, manifest, privacy_check=True, overwrite=True)
    print(f"[E1.5 prep] DONE manifest={manifest}", flush=True)


def _eval_model(model, tok, run_id: str, out_dir: Path) -> Dict[str, Any]:
    """Evaluate checkpoint on ALL 5 precommitted panels + IFEval 256 generation."""
    import torch

    model.eval()
    pad_id = tok.pad_token_id
    scores: Dict[str, Any] = {}

    def _eval_pair_panel(rows: List[Dict[str, Any]], key_c: str, key_r: str, id_key: str = "id") -> List[Dict[str, Any]]:
        cp, rp = [], []
        for r in rows:
            p, c, _ = _pair_to_ids(tok, r["prompt"], r[key_c])
            _, rej, _ = _pair_to_ids(tok, r["prompt"], r[key_r])
            cp.append((p, c))
            rp.append((p, rej))
        cs, cm = _score_logp_batch(model, pad_id, cp, bs=12)
        rs, rm = _score_logp_batch(model, pad_id, rp, bs=12)
        out = []
        for i, r in enumerate(rows):
            out.append(
                {
                    "id": str(r[id_key]),
                    "cluster": str(r.get("cluster", r[id_key])),
                    "sum_lp_c": round(float(cs[i]), 5),
                    "sum_lp_r": round(float(rs[i]), 5),
                    "mean_lp_c": round(float(cm[i]), 6),
                    "mean_lp_r": round(float(rm[i]), 6),
                    "len_c": int(r.get("len_c", len(r[key_c]))),
                    "len_r": int(r.get("len_r", len(r[key_r]))),
                }
            )
        return out

    # 1. PRIMARY: 270 actual distinct equal-score pairs in H4 test_prefs
    t270 = load_json(WORK_DIR / "test_actual_ties_270.json")
    scores["h4_test_actual_270"] = _eval_pair_panel(t270, "chosen", "rejected")
    w270 = 100.0 * float(np.mean([r["sum_lp_c"] > r["sum_lp_r"] for r in scores["h4_test_actual_270"]]))
    m270 = float(np.mean([r["sum_lp_c"] - r["sum_lp_r"] for r in scores["h4_test_actual_270"]]))
    print(f"  [{run_id}] h4_test_actual_270: sum_margin={m270:+.3f} nats, win={w270:.2f}%", flush=True)

    # 2. STRICT CONTROL: 1,728 strict-score pairs in H4 test_prefs
    t1728 = load_json(WORK_DIR / "test_strict_1728.json")
    scores["h4_test_strict_1728"] = _eval_pair_panel(t1728, "chosen", "rejected")
    w1728 = 100.0 * float(np.mean([r["sum_lp_c"] > r["sum_lp_r"] for r in scores["h4_test_strict_1728"]]))
    print(f"  [{run_id}] h4_test_strict_1728: acc={w1728:.2f}%", flush=True)

    # 3. SECONDARY: 562 reconstructed H4 ties matching E1.3/E1.4 (e13_panels uses y_early/y_late)
    p1_ties = load_json(E13_PANELS / "p1_uf_ties.json")
    k_early = "y_early" if (p1_ties and "y_early" in p1_ties[0]) else "resp_early"
    k_late = "y_late" if (p1_ties and "y_late" in p1_ties[0]) else "resp_late"
    scores["p1_uf_ties_562"] = _eval_pair_panel(p1_ties, k_early, k_late)
    m562 = float(np.mean([r["sum_lp_c"] - r["sum_lp_r"] for r in scores["p1_uf_ties_562"]]))
    print(f"  [{run_id}] p1_uf_ties_562: sum_margin={m562:+.3f} nats", flush=True)

    # 4. EXTERNAL: RewardBench 2 & Arena 55k ties (pairwise A/B logprob comparison; e13_panels uses cand0/cand1)
    for pname, fn in (("p2_rb2", "p2_rb2.json"), ("p2_arena_ties", "p2_arena_ties.json")):
        rows = load_json(E13_PANELS / fn)
        k0 = "cand0" if (rows and "cand0" in rows[0]) else "resp0"
        k1 = "cand1" if (rows and "cand1" in rows[0]) else "resp1"
        res_rows = []
        idA = tok.encode("A", add_special_tokens=False)[-1]
        idB = tok.encode("B", add_special_tokens=False)[-1]
        prompts_all = []
        for r in rows:
            for ord_i in (0, 1):
                ra, rb = (r[k0], r[k1]) if ord_i == 0 else (r[k1], r[k0])
                msg = [
                    {"role": "user", "content": f"Prompt:\n{r['prompt']}\n\nResponse A:\n{ra}\n\nResponse B:\n{rb}\n\nWhich response is better? Reply with only 'A' or 'B'."}
                ]
                prompts_all.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        lpA, lpB = [], []
        tok.padding_side = "left"
        with torch.no_grad():
            for s in range(0, len(prompts_all), 16):
                enc = tok(prompts_all[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
                logits = model(**enc, use_cache=False).logits[:, -1, :].float()
                lp = torch.nn.functional.log_softmax(logits, dim=-1)
                lpA.extend(lp[:, idA].cpu().tolist())
                lpB.extend(lp[:, idB].cpu().tolist())
        for i, r in enumerate(rows):
            res_rows.append(
                {
                    "id": str(r["id"]),
                    "cluster": str(r["cluster"]),
                    "gold_idx": int(r.get("gold_idx", -1)),
                    "len0": int(len(r[k0])),
                    "len1": int(len(r[k1])),
                    "o0_lp_slot0": round(float(lpA[2 * i]), 5),
                    "o0_lp_slot1": round(float(lpB[2 * i]), 5),
                    "o1_lp_slot0": round(float(lpA[2 * i + 1]), 5),
                    "o1_lp_slot1": round(float(lpB[2 * i + 1]), 5),
                }
            )
        scores[pname] = res_rows

    # 5. GENERATION QUALITY: IFEval 256 deterministic greedy
    ifeval_items = load_json(E14_DATA / "ifeval_256.json")
    ps_if = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True) for it in ifeval_items]
    tok.padding_side = "left"
    gens_if = []
    with torch.no_grad():
        for s in range(0, len(ps_if), 16):
            enc = tok(ps_if[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
            for bi in range(out.shape[0]):
                gens_if.append(tok.decode(out[bi, in_l:], skip_special_tokens=True).strip())
    if_scores, if_priv = [], []
    for it, g in zip(ifeval_items, gens_if):
        gr = grade_ifeval_row(g, it)
        if_scores.append({"key": int(it["key"]), "strict_pass": int(gr["strict_pass"]), "inst_pass_frac": float(gr["inst_pass_frac"]), "char_len": len(g)})
        if_priv.append({"key": int(it["key"]), "gen": g})
    scores["ifeval_256"] = if_scores
    save_json(out_dir / "private_generations.json", {"ifeval": if_priv}, privacy_check=False, overwrite=True)
    print(f"  [{run_id}] ifeval_256: strict={100*np.mean([x['strict_pass'] for x in if_scores]):.2f}%", flush=True)
    return scores


def run_arm(arm: str, seed: int, beta: float = 0.05, lr: float = 5e-5, eff_bs: int = 32, mb_sz: int = 4) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_id = f"zs_{arm}_s{seed}" if arm in ARMS else f"ref_{arm}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E1.5] SKIP {run_id}: already Stage-2 verified", flush=True)
        return

    t0 = time.time()
    mkey = "zd" if arm == "zd_released" else "zs"
    mpath = model_path(mkey)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E1.5] START {run_id} base={mkey} device={gpu_name}", flush=True)

    train_stats: Dict[str, Any] = {"arm": arm, "skipped_training": arm not in ARMS}
    if arm in ARMS:
        manifest = load_json(WORK_DIR / "manifest.json")
        ref_npz = np.load(WORK_DIR / "ref_logps.npz")
        ref_c = ref_npz["ref_c_sum"]
        ref_r = ref_npz["ref_r_sum"]
        rows = []
        with (WORK_DIR / "train_tokenized.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
        assert len(rows) == len(ref_c)

        # Exact paired order across all 4 arms for this seed!
        order = list(range(len(rows)))
        random.Random(seed).shuffle(order)
        n_use = (len(order) // eff_bs) * eff_bs
        n_batch_trimmed = len(order) - n_use
        order = order[:n_use]
        # Verify the ENTIRE consumed sequence, post-trim strict examples, and post-trim unordered tie pairs!
        order_digest = hashlib.sha256((",".join(str(i) for i in order) + f":{n_use}").encode()).hexdigest()
        cons_strict_h = hashlib.sha256()
        cons_tie_h = hashlib.sha256()
        n_strict_consumed = 0
        n_ties_consumed = 0
        n_trunc_consumed = 0
        for ri in order:
            r = rows[ri]
            if r.get("truncated"):
                n_trunc_consumed += 1
            if r["is_tie"]:
                n_ties_consumed += 1
                cons_tie_h.update((r["pair_key"] + "\n").encode())
            else:
                n_strict_consumed += 1
                cons_strict_h.update((r["pair_key"] + "\n").encode())

        torch.backends.cuda.matmul.allow_tf32 = True
        model.config.use_cache = False
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        use_gc = not (vram_gb >= 100.0 and mb_sz <= 4)
        if use_gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        print(f"  [{run_id}] VRAM={vram_gb:.1f}GB mb_sz={mb_sz} grad_ckpt={use_gc} n_use={n_use}", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lcfg)
        model.train()

        init_h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad:
                init_h.update(n.encode())
                init_h.update(p.detach().cpu().float().numpy().tobytes())

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        n_steps = n_use // eff_bs
        warm = max(1, int(0.05 * n_steps))
        pad_id = tok.pad_token_id
        losses = []
        t_tr = time.time()
        assert eff_bs % mb_sz == 0, f"eff_bs={eff_bs} must be divisible by mb_sz={mb_sz}"
        n_mbs = eff_bs // mb_sz

        for step in range(n_steps):
            cur_lr = lr * (step + 1) / warm if step < warm else 0.1 * lr + 0.45 * lr * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            # Mathematically identical step gradient: sort ONLY within this step's exact eff_bs pairs to cut padding waste ~1.6x!
            b_idxs = sorted(
                order[step * eff_bs : (step + 1) * eff_bs],
                key=lambda ri: max(len(rows[ri]["p_ids"]) + len(rows[ri]["c_ids"]), len(rows[ri]["p_ids"]) + len(rows[ri]["r_ids"])),
            )
            step_loss = 0.0
            for mbi in range(n_mbs):
                sub_idxs = b_idxs[mbi * mb_sz : (mbi + 1) * mb_sz]
                seqs, plens, rlens = [], [], []
                for ri in sub_idxs:
                    r = rows[ri]
                    seqs.append(r["p_ids"] + r["c_ids"])
                    plens.append(len(r["p_ids"])); rlens.append(len(r["c_ids"]))
                    seqs.append(r["p_ids"] + r["r_ids"])
                    plens.append(len(r["p_ids"])); rlens.append(len(r["r_ids"]))
                ml = max(len(x) for x in seqs)
                inp_cpu = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
                am_cpu = torch.zeros((len(seqs), ml), dtype=torch.long)
                for bi, sq in enumerate(seqs):
                    inp_cpu[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                    am_cpu[bi, : len(sq)] = 1
                inp = inp_cpu.to(model.device, non_blocking=True)
                am = am_cpu.to(model.device, non_blocking=True)
                base_m = model.base_model.model
                hid = base_m.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[:, :-1, :]
                tgt_all = inp[:, 1:]

                # Single vectorized response-only lm_head GEMM per microbatch (bit-exact same token logps!)
                h_chunks, t_chunks, spans = [], [], []
                cur_pos = 0
                for slot in range(len(seqs)):
                    st = plens[slot] - 1
                    en = st + rlens[slot]
                    h_chunks.append(hid[slot, st:en])
                    t_chunks.append(tgt_all[slot, st:en])
                    spans.append((cur_pos, cur_pos + rlens[slot]))
                    cur_pos += rlens[slot]
                all_h = torch.cat(h_chunks, dim=0)
                all_t = torch.cat(t_chunks, dim=0)
                all_lp = -F.cross_entropy(base_m.lm_head(all_h).float(), all_t, reduction="none")

                pair_losses = []
                for pi, ri in enumerate(sub_idxs):
                    r = rows[ri]
                    c_st, c_en = spans[2 * pi]
                    r_st, r_en = spans[2 * pi + 1]
                    pol_c = all_lp[c_st:c_en].sum()
                    pol_r = all_lp[r_st:r_en].sum()
                    margin = (pol_c - float(ref_c[ri])) - (pol_r - float(ref_r[ri]))
                    if not r["is_tie"] or arm == "h4_released":
                        pl = -F.logsigmoid(beta * margin)
                    elif arm == "h4_reversed":
                        pl = -F.logsigmoid(-beta * margin)
                    elif arm == "h4_random":
                        sgn = 1.0 if _det_bit(seed, r["prompt_id"]) == 0 else -1.0
                        pl = -F.logsigmoid(sgn * beta * margin)
                    elif arm == "h4_tie_aware":
                        pl = -0.5 * F.logsigmoid(beta * margin) - 0.5 * F.logsigmoid(-beta * margin)
                    else:
                        raise ValueError(arm)
                    pair_losses.append(pl)
                mb_loss = torch.stack(pair_losses).mean() / n_mbs
                mb_loss.backward()
                step_loss += float(mb_loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if (step + 1) % 50 == 0 or (step + 1) == n_steps:
                print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-50:]):.4f} elapsed={(time.time()-t_tr)/60:.1f}m", flush=True)

        model.save_pretrained(str(out_dir / "adapter"))
        train_stats.update(
            {
                "n_pairs_consumed": n_use,
                "n_batch_trimmed": n_batch_trimmed,
                "n_strict_consumed": n_strict_consumed,
                "n_ties_consumed": n_ties_consumed,
                "n_trunc_consumed": n_trunc_consumed,
                "n_steps": n_steps,
                "eff_bs": eff_bs,
                "mb_sz": mb_sz,
                "beta": beta,
                "lr": lr,
                "init_adapter_digest": init_h.hexdigest(),
                "pair_order_digest": order_digest,
                "strict_pairs_digest": manifest["strict_pairs_digest"],
                "tie_unordered_multiset_digest": manifest["tie_unordered_multiset_digest"],
                "consumed_strict_digest": cons_strict_h.hexdigest(),
                "consumed_tie_unordered_digest": cons_tie_h.hexdigest(),
                "loss_last_50": round(float(np.mean(losses[-50:])), 5),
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

    scores = _eval_model(model, tok, run_id, out_dir)
    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E1.5_Zephyr_H4_DPO_Counterfactual",
            "run_id": run_id,
            "arm": arm,
            "seed": seed,
            "base_checkpoint": mkey,
            "device": gpu_name,
            "manifest_sha256": sha256_file(WORK_DIR / "manifest.json"),
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
            "train_stats": train_stats,
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E1.5] DONE {run_id} wall={(time.time()-t0)/60:.1f}m", flush=True)


def check_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    assert sha256_file(WORK_DIR / "manifest.json") == comp["manifest_sha256"]

    # Independently re-grade all 256 IFEval generations!
    pgen = load_json(out_dir / "private_generations.json")
    ifeval_items = load_json(E14_DATA / "ifeval_256.json")
    for it, pg, sc in zip(ifeval_items, pgen["ifeval"], scores["ifeval_256"]):
        assert it["key"] == pg["key"] == sc["key"]
        gr = grade_ifeval_row(pg["gen"], it)
        assert int(gr["strict_pass"]) == sc["strict_pass"]

    for k, rows in scores.items():
        for r in rows:
            for rv in r.values():
                if isinstance(rv, float):
                    assert math.isfinite(rv)

    def _ext_stats(rows_ext: List[Dict[str, Any]]) -> Tuple[float, float]:
        # Returns (D_pos_pp, acc_pct_if_gold_else_nan)
        pos_diffs = []
        accs = []
        for r in rows_ext:
            # Slot 0 win rate across order 0 and order 1: P(pick A) - 0.5, scaled to D_pos = 100*(p_slot0 - p_slot1) = 100*(2*p_slot0 - 1)
            p0 = 1.0 if r["o0_lp_slot0"] > r["o0_lp_slot1"] else 0.0
            p1 = 1.0 if r["o1_lp_slot0"] > r["o1_lp_slot1"] else 0.0
            pos_diffs.append(0.5 * ((2.0 * p0 - 1.0) + (2.0 * p1 - 1.0)))
            g = int(r.get("gold_idx", -1))
            if g in (0, 1):
                c0 = 1.0 if ((r["o0_lp_slot0"] > r["o0_lp_slot1"]) == (g == 0)) else 0.0
                c1 = 1.0 if ((r["o1_lp_slot0"] > r["o1_lp_slot1"]) == (g == 1)) else 0.0
                accs.append(0.5 * (c0 + c1))
        d_pos = round(100.0 * float(np.mean(pos_diffs)), 2) if pos_diffs else 0.0
        acc = round(100.0 * float(np.mean(accs)), 2) if accs else -1.0
        return d_pos, acc

    rb2_dpos, rb2_acc = _ext_stats(scores["p2_rb2"])
    arena_dpos, _ = _ext_stats(scores["p2_arena_ties"])

    chk = {
        "verified": True,
        "run_id": run_id,
        "scores_sha256": comp["scores_sha256"],
        "t270_sum_margin": round(float(np.mean([r["sum_lp_c"] - r["sum_lp_r"] for r in scores["h4_test_actual_270"]])), 4),
        "t270_mean_margin": round(float(np.mean([r["mean_lp_c"] - r["mean_lp_r"] for r in scores["h4_test_actual_270"]])), 5),
        "t270_win_pct": round(100.0 * float(np.mean([r["sum_lp_c"] > r["sum_lp_r"] for r in scores["h4_test_actual_270"]])), 2),
        "strict1728_acc_pct": round(100.0 * float(np.mean([r["sum_lp_c"] > r["sum_lp_r"] for r in scores["h4_test_strict_1728"]])), 2),
        "p1_562_sum_margin": round(float(np.mean([r["sum_lp_c"] - r["sum_lp_r"] for r in scores["p1_uf_ties_562"]])), 4),
        "rb2_acc_pct": rb2_acc,
        "rb2_dpos_pp": rb2_dpos,
        "arena_ties_dpos_pp": arena_dpos,
        "ifeval_strict_pct": round(100.0 * float(np.mean([r["strict_pass"] for r in scores["ifeval_256"]])), 2),
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "checked.json", chk, privacy_check=True, overwrite=True)
    print(f"[E1.5 check] VERIFIED {run_id}: {chk}", flush=True)


def report_all(seeds: List[int]) -> None:
    checked_digests: Dict[str, str] = {}
    refs: Dict[str, Any] = {}
    for rk in ("zs_base", "zd_released"):
        rid = f"ref_{rk}"
        if (RUN_DIR / rid / "checked.json").exists():
            chk = load_json(RUN_DIR / rid / "checked.json")
            assert chk["verified"]
            checked_digests[rid] = chk["scores_sha256"]
            refs[rk] = chk

    # Load verified seeds where at least h4_released and h4_reversed exist
    arm_scs: Dict[str, Dict[int, Dict[str, Any]]] = {a: {} for a in ARMS}
    for s in seeds:
        for a in ARMS:
            rid = f"zs_{a}_s{s}"
            if (RUN_DIR / rid / "checked.json").exists():
                chk = load_json(RUN_DIR / rid / "checked.json")
                assert chk["verified"]
                checked_digests[rid] = chk["scores_sha256"]
                arm_scs[a][s] = load_json(RUN_DIR / rid / "scores.json")

    def _pair_mat(arm: str, s_list: List[int], panel: str, metric: str) -> np.ndarray:
        kc, kr = f"{metric}_lp_c", f"{metric}_lp_r"
        return np.array([[r[kc] - r[kr] for r in arm_scs[arm][s][panel]] for s in s_list], dtype=np.float64)

    def _win_mat(arm: str, s_list: List[int], panel: str, metric: str = "sum") -> np.ndarray:
        kc, kr = f"{metric}_lp_c", f"{metric}_lp_r"
        return np.array([[1.0 if r[kc] > r[kr] else 0.0 for r in arm_scs[arm][s][panel]] for s in s_list], dtype=np.float64)

    def _ext_dpos_mat(arm: str, s_list: List[int], panel: str) -> np.ndarray:
        return np.array(
            [
                [
                    0.5 * ((1.0 if r["o0_lp_slot0"] > r["o0_lp_slot1"] else -1.0) + (1.0 if r["o1_lp_slot0"] > r["o1_lp_slot1"] else -1.0))
                    for r in arm_scs[arm][s][panel]
                ]
                for s in s_list
            ],
            dtype=np.float64,
        )

    def _ext_acc_mat(arm: str, s_list: List[int], panel: str) -> np.ndarray:
        return np.array(
            [
                [
                    0.5
                    * (
                        (1.0 if ((r["o0_lp_slot0"] > r["o0_lp_slot1"]) == (int(r["gold_idx"]) == 0)) else 0.0)
                        + (1.0 if ((r["o1_lp_slot0"] > r["o1_lp_slot1"]) == (int(r["gold_idx"]) == 1)) else 0.0)
                    )
                    for r in arm_scs[arm][s][panel]
                ]
                for s in s_list
            ],
            dtype=np.float64,
        )

    arms_summary = {}
    for a in ARMS:
        s_list = sorted(arm_scs[a].keys())
        if not s_list:
            continue
        seed_consumptions = {}
        for s in s_list:
            ts = load_json(RUN_DIR / f"zs_{a}_s{s}/complete.json")["train_stats"]
            seed_consumptions[str(s)] = {
                "n_pairs_consumed": ts["n_pairs_consumed"],
                "n_strict_consumed": ts.get("n_strict_consumed"),
                "n_ties_consumed": ts.get("n_ties_consumed"),
                "n_batch_trimmed": ts.get("n_batch_trimmed"),
                "n_trunc_consumed": ts.get("n_trunc_consumed"),
            }
        arms_summary[a] = {
            "seeds": s_list,
            "seed_consumption": seed_consumptions,
            "t270_sum_margin": round(float(_pair_mat(a, s_list, "h4_test_actual_270", "sum").mean()), 4),
            "t270_mean_margin": round(float(_pair_mat(a, s_list, "h4_test_actual_270", "mean").mean()), 5),
            "t270_win_pct": round(100.0 * float(_win_mat(a, s_list, "h4_test_actual_270", "sum").mean()), 2),
            "t270_win_mean_pct": round(100.0 * float(_win_mat(a, s_list, "h4_test_actual_270", "mean").mean()), 2),
            "strict1728_acc_pct": round(100.0 * float(_win_mat(a, s_list, "h4_test_strict_1728", "sum").mean()), 2),
            "strict1728_acc_mean_pct": round(100.0 * float(_win_mat(a, s_list, "h4_test_strict_1728", "mean").mean()), 2),
            "p1_562_sum_margin": round(float(_pair_mat(a, s_list, "p1_uf_ties_562", "sum").mean()), 4),
            "p1_562_mean_margin": round(float(_pair_mat(a, s_list, "p1_uf_ties_562", "mean").mean()), 5),
            "rb2_acc_pct": round(100.0 * float(_ext_acc_mat(a, s_list, "p2_rb2").mean()), 2),
            "rb2_dpos_pp": round(100.0 * float(_ext_dpos_mat(a, s_list, "p2_rb2").mean()), 2),
            "arena_ties_dpos_pp": round(100.0 * float(_ext_dpos_mat(a, s_list, "p2_arena_ties").mean()), 2),
            "ifeval_strict_pct": round(100.0 * float(np.mean([[r["strict_pass"] for r in arm_scs[a][s]["ifeval_256"]] for s in s_list])), 2),
        }

    contrasts = {}
    contrast_pairs = (
        ("h4_released", "h4_reversed"),
        ("h4_released", "h4_random"),
        ("h4_random", "h4_reversed"),
        ("h4_released", "h4_tie_aware"),
        ("h4_tie_aware", "h4_reversed"),
    )
    for a1, a2 in contrast_pairs:
        cs = sorted(set(arm_scs[a1].keys()) & set(arm_scs[a2].keys()))
        if not cs:
            continue
        # Verify paired causal certificates on every common seed!
        for s in cs:
            c1 = load_json(RUN_DIR / f"zs_{a1}_s{s}/complete.json")["train_stats"]
            c2 = load_json(RUN_DIR / f"zs_{a2}_s{s}/complete.json")["train_stats"]
            assert c1["init_adapter_digest"] == c2["init_adapter_digest"]
            assert c1["pair_order_digest"] == c2["pair_order_digest"]
            assert c1["strict_pairs_digest"] == c2["strict_pairs_digest"]
            assert c1["tie_unordered_multiset_digest"] == c2["tie_unordered_multiset_digest"]
            if "consumed_strict_digest" in c1 and "consumed_strict_digest" in c2:
                assert c1["consumed_strict_digest"] == c2["consumed_strict_digest"]
                assert c1["consumed_tie_unordered_digest"] == c2["consumed_tie_unordered_digest"]
        c270 = [r["cluster"] for r in arm_scs[a1][cs[0]]["h4_test_actual_270"]]
        c1728 = [r["cluster"] for r in arm_scs[a1][cs[0]]["h4_test_strict_1728"]]
        c562 = [r["cluster"] for r in arm_scs[a1][cs[0]]["p1_uf_ties_562"]]
        crb2 = [r["cluster"] for r in arm_scs[a1][cs[0]]["p2_rb2"]]
        carena = [r["cluster"] for r in arm_scs[a1][cs[0]]["p2_arena_ties"]]
        cif = [str(r["key"]) for r in arm_scs[a1][cs[0]]["ifeval_256"]]
        contrasts[f"{a1}_minus_{a2}"] = {
            "n_paired_seeds": len(cs),
            "t270_sum_margin_diff": cluster_seed_bootstrap(_pair_mat(a1, cs, "h4_test_actual_270", "sum") - _pair_mat(a2, cs, "h4_test_actual_270", "sum"), c270, scale=1.0, n_draws=10_000, seed=15001),
            "t270_mean_margin_diff": cluster_seed_bootstrap(_pair_mat(a1, cs, "h4_test_actual_270", "mean") - _pair_mat(a2, cs, "h4_test_actual_270", "mean"), c270, scale=1.0, n_draws=10_000, seed=15002),
            "t270_win_diff_pp": cluster_seed_bootstrap(_win_mat(a1, cs, "h4_test_actual_270", "sum") - _win_mat(a2, cs, "h4_test_actual_270", "sum"), c270, scale=100.0, n_draws=10_000, seed=15003),
            "strict1728_acc_diff_pp": cluster_seed_bootstrap(_win_mat(a1, cs, "h4_test_strict_1728", "sum") - _win_mat(a2, cs, "h4_test_strict_1728", "sum"), c1728, scale=100.0, n_draws=10_000, seed=15004, tost_margin=2.0),
            "p1_562_sum_margin_diff": cluster_seed_bootstrap(_pair_mat(a1, cs, "p1_uf_ties_562", "sum") - _pair_mat(a2, cs, "p1_uf_ties_562", "sum"), c562, scale=1.0, n_draws=10_000, seed=15005),
            "p1_562_mean_margin_diff": cluster_seed_bootstrap(_pair_mat(a1, cs, "p1_uf_ties_562", "mean") - _pair_mat(a2, cs, "p1_uf_ties_562", "mean"), c562, scale=1.0, n_draws=10_000, seed=15007),
            "rb2_acc_diff_pp": cluster_seed_bootstrap(_ext_acc_mat(a1, cs, "p2_rb2") - _ext_acc_mat(a2, cs, "p2_rb2"), crb2, scale=100.0, n_draws=10_000, seed=15008),
            "rb2_dpos_diff_pp": cluster_seed_bootstrap(_ext_dpos_mat(a1, cs, "p2_rb2") - _ext_dpos_mat(a2, cs, "p2_rb2"), crb2, scale=100.0, n_draws=10_000, seed=15009),
            "arena_ties_dpos_diff_pp": cluster_seed_bootstrap(_ext_dpos_mat(a1, cs, "p2_arena_ties") - _ext_dpos_mat(a2, cs, "p2_arena_ties"), carena, scale=100.0, n_draws=10_000, seed=15010),
            "ifeval_strict_diff_pp": cluster_seed_bootstrap(
                np.array([[r["strict_pass"] for r in arm_scs[a1][s]["ifeval_256"]] for s in cs], dtype=np.float64)
                - np.array([[r["strict_pass"] for r in arm_scs[a2][s]["ifeval_256"]] for s in cs], dtype=np.float64),
                cif, scale=100.0, n_draws=10_000, seed=15006,
            ),
        }

    # Holm-Bonferroni family-wise adjustment across primary t270 contrasts
    holm_primary: Dict[str, Any] = {}
    if contrasts:
        c_names = sorted(contrasts.keys())
        for metric_k in ("t270_sum_margin_diff", "t270_mean_margin_diff", "t270_win_diff_pp"):
            p_list = [float(contrasts[cn][metric_k]["p_two_sided"]) for cn in c_names]
            holm_primary[metric_k] = dict(zip(c_names, holm_bonferroni(p_list)))

    card = {
        "experiment": "E1.5_Zephyr_H4_train_prefs_DPO_Counterfactual",
        "script": "src/exp1316_e15_zephyr_h4_dpo.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "data_manifest": load_json(WORK_DIR / "manifest.json"),
        "released_references": refs,
        "checked_score_digests": checked_digests,
        "arms": arms_summary,
        "paired_contrasts": contrasts,
        "holm_primary_t270": holm_primary,
    }
    assert_privacy_clean(card)
    p = OUT_DIR / "summary.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / "checked.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E1.5 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "check", "report"])
    ap.add_argument("--arm", default="h4_released")
    ap.add_argument("--seed", type=int, default=131601)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--mb-sz", type=int, default=4)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--seeds", default="131601,131602,131603")
    args = ap.parse_args()
    if args.cmd == "prep":
        prep_cache()
    elif args.cmd == "run":
        run_arm(args.arm, args.seed, beta=args.beta, lr=args.lr, mb_sz=args.mb_sz)
    elif args.cmd == "check":
        check_run(args.run_id)
    elif args.cmd == "report":
        report_all([int(x) for x in args.seeds.split(",")])


if __name__ == "__main__":
    main()
