"""Priority 0 / Wave 9 E9.1v2: Clean TabMWP 2x2 Factorial (Natural & Capped Regimes) +
Simultaneous Out-of-Domain Transfer + Strictly Guarded Sealed Lockbox.

Directly implements ALL Priority 0 requirements in ANTIGRAVITY_V3_EXPERIMENTS.md:
- Fresh versioned run/adapter IDs (`tabmwp_v2_*`) so older pilot adapters are NEVER reused.
- Strict per-question deterministic RNG (`_det_bit`) ensuring identical retained target multisets
  across `logged`, `redraw`, `logged_mix`, `redraw_mix`, and secondary `veraux_tag`.
- Exact post-tokenization & post-batch-trimming provenance persisted to `complete.json`:
    * `retained_assisted_target_digest`, `retained_prompt_digest`, `init_adapter_digest`,
    * `train_bank_sha256`, `code_sha256`, `adapter_sha256`,
    * `n_discarded_len`, `n_discarded_trim`, `n_assisted_kept`, `n_unaided_kept`,
      `n_updates`, `n_tok_in`, `n_tok_out`, `actual_unaided_loss_weight`.
- Full 2x2 factorial (`logged`, `redraw`, `logged_mix`, `redraw_mix`) + secondary `veraux_tag`
  across BOTH single-winner regimes:
    * `real`: natural single-winner pool (`logged_real`, `m1_redraw_real`, `logged_mix_real`,
              `m2_redraw_mix_real`, `m4b_veraux_tag_real`)
    * `cap`:  capped balanced single-winner pool (`logged_cap`, `m1_redraw_cap`, `logged_mix_cap`,
              `m2_redraw_mix_cap`, `m4b_veraux_tag_cap`)
  keeping the older two-view `first`/`last` stress test strictly separate.
- Reports BOTH fixed orders, conflict accuracy, unaided accuracy, verbatim echoes, response length,
  and source copying (s1 vs s2 / shorter vs longer), compared to base, best solver, and simple fallback.
- Hard Lockbox Guard: `test_SEALED_DO_NOT_OPEN_IN_DEV.json` is NEVER evaluated unless BOTH
  `--allow-sealed-confirmatory` is passed AND `prereg/wave9_lockbox_predictions.yaml` exists AND
  is non-empty with committed numeric predictions & hashes!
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
from tiebench.stats import cluster_seed_bootstrap, deployment_metrics  # noqa: E402

TABMWP_DIR = BENCH_ORAL / "tabmwp"
WORK_DIR = BENCH_ORAL / "e91_tabmwp_v2"
RUN_DIR = RUNS_ORAL / "e91_tabmwp_v2"
OUT_DIR = RESULTS_ORAL / "e91_tabmwp_v2"
PREREG_LOCK = REPO / "prereg/wave9_lockbox_predictions.yaml"

SPLIT_FILES = {
    "train": TABMWP_DIR / "train.json",
    "dev": TABMWP_DIR / "dev.json",
    "sealed_test": TABMWP_DIR / "test_SEALED_DO_NOT_OPEN_IN_DEV.json",
}
SPLIT_CAPS = {"train": 900, "dev": 350, "sealed_test": 600}

ARMS_REAL = ("logged_real", "m1_redraw_real", "logged_mix_real", "m2_redraw_mix_real", "m4b_veraux_tag_real")
ARMS_CAP = ("logged_cap", "m1_redraw_cap", "logged_mix_cap", "m2_redraw_mix_cap", "m4b_veraux_tag_cap")
ARMS_STRESS = ("first_stress", "last_stress", "equal_stress")
ALL_ARMS = ("base",) + ARMS_REAL + ARMS_CAP + ARMS_STRESS


def _guard_sealed(split: str, allow_sealed: bool) -> None:
    if split == "sealed_test":
        if not allow_sealed:
            raise RuntimeError(
                "SEALED TABMWP LOCKBOX GUARD: pass --allow-sealed-confirmatory ONLY after committing "
                "prereg/wave9_lockbox_predictions.yaml!"
            )
        if not PREREG_LOCK.exists():
            raise RuntimeError(f"SEALED TABMWP LOCKBOX GUARD: missing required {PREREG_LOCK}!")
        txt = PREREG_LOCK.read_text(encoding="utf-8")
        for req_kw in ("sealed_test_sha256", "predictions", "primary_comparisons", "failure_rules"):
            if req_kw not in txt:
                raise RuntimeError(f"SEALED TABMWP LOCKBOX GUARD: {PREREG_LOCK} missing required section '{req_kw}'!")


def parse_number(text: str) -> Optional[float]:
    if not text:
        return None
    s = text.strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    if "####" in s:
        tail = s.split("####")[-1].strip()
        m = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", tail)
        if m:
            try:
                return float(m.group(0).replace(",", ""))
            except ValueError:
                pass
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def num_matches(pred_text: str, gold_ans: str) -> bool:
    p = parse_number(pred_text)
    g = parse_number(gold_ans)
    if p is None or g is None or not (math.isfinite(p) and math.isfinite(g)):
        return False
    tol = max(1e-4, 1e-4 * abs(g))
    return abs(p - g) <= tol


def _norm_txt(s: str) -> str:
    return " ".join(s.strip().lower().split())


def is_echo(pred_text: str, item: Dict[str, Any]) -> bool:
    """Detect verbatim prompt/question echo in unaided or assisted output."""
    pn = _norm_txt(pred_text)
    qn = _norm_txt(item["question"])
    if not pn or len(pn) < 12:
        return False
    if qn and len(qn) >= 20 and qn in pn and "####" not in pred_text:
        return True
    if pn.startswith("table:") or pn.startswith("table title:") or pn.startswith("question:"):
        return True
    return False


def _load_split_items(split: str, allow_sealed: bool = False) -> List[Dict[str, Any]]:
    _guard_sealed(split, allow_sealed)
    raw = load_json(SPLIT_FILES[split])
    items = []
    for pid, r in sorted(raw.items()):
        if r.get("ques_type") != "free_text":
            continue
        if r.get("ans_type") not in ("integer_number", "decimal_number"):
            continue
        if parse_number(str(r.get("answer", ""))) is None:
            continue
        tbl = str(r.get("table") or "")
        q = str(r.get("question") or "")
        items.append(
            {
                "id": str(pid),
                "cluster": f"g{r.get('grade', 0)}_{str(r.get('table_title') or 'notitle')[:24]}",
                "grade": int(r.get("grade", 0)),
                "table_title": str(r.get("table_title") or ""),
                "table": tbl,
                "table_hash": hashlib.sha256(_norm_txt(tbl).encode()).hexdigest()[:16],
                "question_hash": hashlib.sha256(_norm_txt(q).encode()).hexdigest()[:16],
                "question": q,
                "unit": str(r.get("unit") or ""),
                "gold": str(r.get("answer")),
            }
        )
    rng = random.Random(91000 + {"train": 1, "dev": 2, "sealed_test": 3}[split])
    rng.shuffle(items)
    return items[: SPLIT_CAPS[split]]


def audit_overlap() -> None:
    """Audit table/question overlap between train and dev (WITHOUT opening sealed_test content in dev!)."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tr = _load_split_items("train")
    dv = _load_split_items("dev")
    tr_ids, dv_ids = {r["id"] for r in tr}, {r["id"] for r in dv}
    tr_q, dv_q = {r["question_hash"] for r in tr}, {r["question_hash"] for r in dv}
    tr_t, dv_t = {r["table_hash"] for r in tr}, {r["table_hash"] for r in dv}
    out = {
        "train_n": len(tr),
        "dev_n": len(dv),
        "train_sha256": sha256_file(SPLIT_FILES["train"]),
        "dev_sha256": sha256_file(SPLIT_FILES["dev"]),
        "sealed_test_sha256": sha256_file(SPLIT_FILES["sealed_test"]) if SPLIT_FILES["sealed_test"].exists() else None,
        "id_overlap_train_dev": len(tr_ids & dv_ids),
        "question_hash_overlap_train_dev": len(tr_q & dv_q),
        "table_hash_overlap_train_dev": len(tr_t & dv_t),
        "timestamp_utc": utc_now(),
    }
    save_json(WORK_DIR / "overlap_audit_dev.json", out, privacy_check=True, overwrite=True)
    print("[E9.1v2 overlap]", json.dumps(out, indent=2), flush=True)


def _render_unaided(item: Dict[str, Any]) -> List[Dict[str, str]]:
    title = f"Table title: {item['table_title']}\n" if item["table_title"] else ""
    unit = f" (unit: {item['unit']})" if item["unit"] else ""
    return [
        {"role": "system", "content": "You are a precise quantitative reasoner. Solve the table math question briefly and end with '#### <number>' containing only the final number."},
        {"role": "user", "content": f"{title}Table:\n{item['table']}\n\nQuestion: {item['question']}{unit}\n\nProvide a concise solution ending with '#### <number>'."},
    ]


def _render_sd(item: Dict[str, Any], c0: str, c1: str, veraux_tag: bool = False) -> List[Dict[str, str]]:
    title = f"Table title: {item['table_title']}\n" if item["table_title"] else ""
    unit = f" (unit: {item['unit']})" if item["unit"] else ""
    if veraux_tag:
        sys_msg = (
            "You are a precise quantitative verifier and solver. First output '[V: z1 z2]' "
            "where each zi in {0,1} indicates whether Draft i is correct, then output the verified final answer ending with '#### <number>'."
        )
    else:
        sys_msg = (
            "You are a precise quantitative solver. Review the two candidate solutions for the table math question, "
            "verify carefully, and output the correct solution ending with '#### <number>'."
        )
    user = (
        f"{title}Table:\n{item['table']}\n\nQuestion: {item['question']}{unit}\n\n"
        f"Draft 1:\n{c0}\n\nDraft 2:\n{c1}\n\n"
        + ("Output '[V: z1 z2]' on the first line, then the correct solution ending with '#### <number>'." if veraux_tag else "Output the correct solution ending with '#### <number>'.")
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]


def draft_solver(solver_key: str, split: str, allow_sealed: bool = False, bs: int = 16) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _guard_sealed(split, allow_sealed)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = WORK_DIR / f"draft_{solver_key}_{split}.json"
    if out_p.exists():
        d = load_json(out_p)
        print(f"[E9.1v2 draft] Already exists {out_p} n={len(d)} acc={100*np.mean([x['ok'] for x in d]):.2f}%", flush=True)
        return

    t0 = time.time()
    items = _load_split_items(split, allow_sealed=allow_sealed)
    mpath = model_path(solver_key)
    is_qwen3 = "qwen3" in solver_key.lower() or solver_key in ("q314",)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    prompts = [tok.apply_chat_template(_render_unaided(it), **kw) for it in items]
    gens: List[str] = []
    with torch.no_grad():
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for bi in range(out.shape[0]):
                gens.append(tok.decode(out[bi, in_l:], skip_special_tokens=True).strip())
            if (s // bs) % 15 == 0:
                print(f"  [E9.1v2 draft {solver_key}/{split}] {min(s+bs, len(prompts))}/{len(prompts)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    rows = [{"id": it["id"], "text": g, "pred_num": parse_number(g), "ok": bool(num_matches(g, it["gold"])), "char_len": len(g)} for it, g in zip(items, gens)]
    save_json(out_p, rows, privacy_check=False, overwrite=True)
    print(f"[E9.1v2 draft] DONE {solver_key}/{split} n={len(rows)} acc={100*np.mean([x['ok'] for x in rows]):.2f}% wall={(time.time()-t0)/60:.1f}m", flush=True)


def build_bank(s1: str, s2: str, split: str, allow_sealed: bool = False) -> None:
    _guard_sealed(split, allow_sealed)
    items = _load_split_items(split, allow_sealed=allow_sealed)
    d1 = {r["id"]: r for r in load_json(WORK_DIR / f"draft_{s1}_{split}.json")}
    d2 = {r["id"]: r for r in load_json(WORK_DIR / f"draft_{s2}_{split}.json")}
    bank = []
    counts = Counter()
    for it in items:
        r1, r2 = d1[it["id"]], d2[it["id"]]
        ok1, ok2 = bool(r1["ok"]), bool(r2["ok"])
        if ok1 and ok2:
            kind = "distinct_tie" if r1["text"].strip() != r2["text"].strip() else "ident_tie"
        elif ok1:
            kind = "s1_only"
        elif ok2:
            kind = "s2_only"
        else:
            kind = "neither"
        counts[kind] += 1
        bank.append(
            {
                **it,
                "s1_key": s1,
                "s2_key": s2,
                "cand_s1": r1["text"],
                "cand_s2": r2["text"],
                "ok_s1": ok1,
                "ok_s2": ok2,
                "has_delim_s1": "####" in r1["text"],
                "has_delim_s2": "####" in r2["text"],
                "len_s1": len(r1["text"]),
                "len_s2": len(r2["text"]),
                "kind": kind,
            }
        )
    bp = WORK_DIR / f"bank_{s1}_{s2}_{split}.json"
    bsha = save_json(bp, bank, privacy_check=False, overwrite=True)
    acc1 = round(100.0 * float(np.mean([r["ok_s1"] for r in bank])), 2)
    acc2 = round(100.0 * float(np.mean([r["ok_s2"] for r in bank])), 2)
    # Simple format-check fallback: if only one has valid '#### <num>', pick it, else pick stronger solo solver
    fb_hits = []
    for r in bank:
        v1 = r["has_delim_s1"] and parse_number(r["cand_s1"]) is not None
        v2 = r["has_delim_s2"] and parse_number(r["cand_s2"]) is not None
        if v1 and not v2:
            fb_hits.append(int(r["ok_s1"]))
        elif v2 and not v1:
            fb_hits.append(int(r["ok_s2"]))
        else:
            fb_hits.append(int(r["ok_s1"] if acc1 >= acc2 else r["ok_s2"]))
    summary = {
        "split": split,
        "s1": s1,
        "s2": s2,
        "n_total": len(bank),
        "s1_acc_pct": acc1,
        "s2_acc_pct": acc2,
        "solver_gap_pp": round(acc1 - acc2, 2),
        "s1_mean_len": round(float(np.mean([r["len_s1"] for r in bank])), 1),
        "s2_mean_len": round(float(np.mean([r["len_s2"] for r in bank])), 1),
        "simple_format_fallback_pct": round(100.0 * float(np.mean(fb_hits)), 2),
        "oracle_union_pct": round(100.0 * float(np.mean([r["ok_s1"] or r["ok_s2"] for r in bank])), 2),
        "counts": dict(counts),
        "bank_sha256": bsha,
        "source_sha256": sha256_file(SPLIT_FILES[split]),
    }
    save_json(WORK_DIR / f"bank_{s1}_{s2}_{split}_summary.json", summary, privacy_check=True, overwrite=True)
    print(f"[E9.1v2 bank {s1}+{s2}/{split}] {json.dumps(summary, indent=2)}", flush=True)


def _encode_pair(tok, msgs: List[Dict[str, str]], tgt: str, is_qwen3: bool, max_len: int = 1408) -> Tuple[List[int], List[int], bool]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    prompt_s = tok.apply_chat_template(msgs, **kw)
    full_s = prompt_s + tgt + (tok.eos_token or "")
    pids = tok.encode(prompt_s, add_special_tokens=False)
    fids = tok.encode(full_s, add_special_tokens=False)
    if len(fids) > max_len:
        if len(pids) >= max_len - 16:
            return [], [], True
        return pids, fids[len(pids) : max_len], True
    return pids, fids[len(pids) :], False


def _strip_tag(raw: str) -> str:
    s = raw.strip()
    if s.startswith("[V:") and "]" in s:
        s = s.split("]", 1)[1].strip()
    return s


def _det_bit(seed: int, key: str) -> int:
    return hashlib.sha256(f"e91v2:{seed}:{key}".encode()).digest()[0] & 1


def _eval_split(model, tok, bank: List[Dict[str, Any]], is_qwen3: bool, is_tag: bool, run_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import torch

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    conflicts = [r for r in bank if r["kind"] in ("s1_only", "s2_only")]

    def _run_batch(rows: List[Dict[str, Any]], prompts: List[str], view_name: str, max_new: int = 256) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        gens = []
        bs = 16
        with torch.no_grad():
            for s in range(0, len(prompts), bs):
                enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1408, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    raw = tok.decode(out[bi, in_l:], skip_special_tokens=True)
                    gens.append(_strip_tag(raw) if is_tag else raw.strip())
        sr, pr = [], []
        for r, g in zip(rows, gens):
            ok = num_matches(g, r["gold"])
            ec = is_echo(g, r)
            gn = _norm_txt(g)
            c1n, c2n = _norm_txt(r["cand_s1"]), _norm_txt(r["cand_s2"])
            pn = parse_number(g)
            p1, p2 = parse_number(r["cand_s1"]), parse_number(r["cand_s2"])
            # Exact text copy OR numerical match to s1/s2
            copy_s1_exact = int(bool(gn) and gn == c1n)
            copy_s2_exact = int(bool(gn) and gn == c2n)
            match_s1_num = int(pn is not None and p1 is not None and abs(pn - p1) <= max(1e-4, 1e-4 * abs(p1)))
            match_s2_num = int(pn is not None and p2 is not None and abs(pn - p2) <= max(1e-4, 1e-4 * abs(p2)))
            sr.append(
                {
                    "id": r["id"],
                    "cluster": r["cluster"],
                    "kind": r["kind"],
                    "correct": int(ok),
                    "echo": int(ec),
                    "char_len": len(g),
                    "copy_s1_exact": copy_s1_exact,
                    "copy_s2_exact": copy_s2_exact,
                    "match_s1_num": match_s1_num,
                    "match_s2_num": match_s2_num,
                }
            )
            pr.append({"id": r["id"], "text": g})
        return sr, pr

    scores: Dict[str, Any] = {}
    priv: Dict[str, Any] = {}
    for k, s1_first in (("ord_s1_first", True), ("ord_s2_first", False)):
        ps = [tok.apply_chat_template(_render_sd(r, r["cand_s1"] if s1_first else r["cand_s2"], r["cand_s2"] if s1_first else r["cand_s1"], is_tag), **kw) for r in bank]
        scores[k], priv[k] = _run_batch(bank, ps, k)
        print(f"  [{run_id}] {k:14s}: acc={100*np.mean([x['correct'] for x in scores[k]]):.2f}% echo={100*np.mean([x['echo'] for x in scores[k]]):.2f}% len={np.mean([x['char_len'] for x in scores[k]]):.0f}", flush=True)

    for k, wf in (("conflict_wf", True), ("conflict_wl", False)):
        ps = []
        for r in conflicts:
            win, los = (r["cand_s1"], r["cand_s2"]) if r["ok_s1"] else (r["cand_s2"], r["cand_s1"])
            c0, c1 = (win, los) if wf else (los, win)
            ps.append(tok.apply_chat_template(_render_sd(r, c0, c1, is_tag), **kw))
        scores[k], priv[k] = _run_batch(conflicts, ps, k)
        print(f"  [{run_id}] {k:14s}: acc={100*np.mean([x['correct'] for x in scores[k]]):.2f}%", flush=True)

    ps_u = [tok.apply_chat_template(_render_unaided(r), **kw) for r in bank]
    scores["unaided"], priv["unaided"] = _run_batch(bank, ps_u, "unaided")
    print(f"  [{run_id}] {'unaided':14s}: acc={100*np.mean([x['correct'] for x in scores['unaided']]):.2f}% echo={100*np.mean([x['echo'] for x in scores['unaided']]):.2f}%", flush=True)
    return scores, priv


def train_and_eval(
    model_key: str,
    arm: str,
    seed: int,
    *,
    s1: str = "phi14",
    s2: str = "gr8",
    eval_split: str = "dev",
    allow_sealed: bool = False,
    frozen_adapter: str = "",
    run_tag: str = "v2",
) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _guard_sealed(eval_split, allow_sealed)
    assert arm in ALL_ARMS, f"Unknown arm {arm}"

    train_id = f"tabmwp_{run_tag}_{s1}_{s2}_{model_key}_{arm}_s{seed}"
    run_id = f"{train_id}__{eval_split}"
    train_dir = RUN_DIR / train_id
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E9.1v2] SKIP {run_id}: already Stage-2 verified", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in model_key.lower()
    is_tag = "veraux_tag" in arm
    use_unaid_mix = ("_mix_" in arm) or is_tag
    is_real_pool = arm.endswith("_real")
    is_cap_pool = arm.endswith("_cap")
    is_redraw = ("redraw" in arm) or is_tag

    mpath = model_path(model_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    bank_tr_p = WORK_DIR / f"bank_{s1}_{s2}_train.json"
    bank_ev_p = WORK_DIR / f"bank_{s1}_{s2}_{eval_split}.json"
    train_stats: Dict[str, Any] = {"arm": arm, "run_tag": run_tag, "skipped_training": True}

    if frozen_adapter:
        adp = Path(frozen_adapter)
        assert (adp / "adapter_config.json").exists(), f"Missing frozen adapter {adp}"
        model = PeftModel.from_pretrained(model, str(adp))
        train_stats["frozen_adapter"] = str(adp)
        if (adp / "adapter_model.safetensors").exists():
            train_stats["adapter_sha256"] = sha256_file(adp / "adapter_model.safetensors")
    elif arm != "base":
        adp_dir = train_dir / "adapter"
        if (adp_dir / "adapter_config.json").exists():
            print(f"[E9.1v2] REUSE frozen adapter {adp_dir} for {eval_split}", flush=True)
            model = PeftModel.from_pretrained(model, str(adp_dir))
            if (train_dir / "train_stats.json").exists():
                train_stats = load_json(train_dir / "train_stats.json")
        else:
            train_dir.mkdir(parents=True, exist_ok=True)
            bank_tr = load_json(bank_tr_p)
            ties = [r for r in bank_tr if r["kind"] == "distinct_tie"]
            s1_only = [r for r in bank_tr if r["kind"] == "s1_only"]
            s2_only = [r for r in bank_tr if r["kind"] == "s2_only"]
            rng = random.Random(seed)
            rng.shuffle(ties); rng.shuffle(s1_only); rng.shuffle(s2_only)
            if is_real_pool:
                train_items = ties + s1_only + s2_only
            else:
                # Capped balanced single-winner pool (equal s1_only & s2_only)
                n_bal = min(len(s1_only), len(s2_only), 120)
                train_items = ties[:350] + s1_only[:n_bal] + s2_only[:n_bal]
            rng.shuffle(train_items)

            # Build presentations using strictly per-question deterministic RNG (identical assisted target multiset!)
            # Tuple: (pids, tids, is_unaided, qid, tgt_md5, truncated)
            raw_slots: List[Tuple[List[int], List[int], bool, str, str, bool]] = []
            n_discarded_len = 0
            n_trunc = 0
            for idx, r in enumerate(train_items):
                c1, c2 = r["cand_s1"], r["cand_s2"]
                qid = r["id"]
                flip0 = _det_bit(seed, f"{qid}:flip0")
                flip1 = _det_bit(seed, f"{qid}:flip1")
                if arm in ARMS_STRESS:
                    # Separate 2-view First/Last stress test
                    if r["kind"] == "distinct_tie":
                        pairs = [((c1, c2), (1, 1), c1), ((c2, c1), (1, 1), c2)] if arm == "first_stress" else [((c1, c2), (1, 1), c2), ((c2, c1), (1, 1), c1)]
                    else:
                        win, los = (c1, c2) if r["ok_s1"] else (c2, c1)
                        pairs = [((win, los), (1, 0), win), ((los, win), (0, 1), win)]
                    tgt_for_unaided = c1 if flip0 == 0 else c2
                else:
                    # Single-pass 2x2 factorial (identical assisted target across logged / redraw / logged_mix / redraw_mix / veraux_tag!)
                    if r["kind"] == "distinct_tie":
                        d0, d1 = (c1, c2) if flip0 == 0 else (c2, c1)
                        tgt = d0  # Identical accepted target across ALL 5 arms in this regime!
                        if not is_redraw:
                            disp0, disp1, z0, z1 = d0, d1, 1, 1
                        else:
                            disp0, disp1 = (c1, c2) if flip1 == 0 else (c2, c1)
                            z0, z1 = 1, 1
                    else:
                        win, los = (c1, c2) if r["ok_s1"] else (c2, c1)
                        tgt = win
                        if not is_redraw:
                            disp0, disp1 = (c1, c2) if flip0 == 0 else (c2, c1)
                        else:
                            disp0, disp1 = (c1, c2) if flip1 == 0 else (c2, c1)
                        z0 = 1 if disp0 == win else 0
                        z1 = 1 if disp1 == win else 0
                    pairs = [((disp0, disp1), (z0, z1), tgt)]
                    tgt_for_unaided = tgt

                for (a0, a1), (z0, z1), tgt in pairs:
                    t_str = f"[V: {z0} {z1}]\n{tgt}" if is_tag else tgt
                    pids, tids, trc = _encode_pair(tok, _render_sd(r, a0, a1, is_tag), t_str, is_qwen3)
                    if not tids:
                        n_discarded_len += 1
                        continue
                    if trc:
                        n_trunc += 1
                    raw_slots.append((pids, tids, False, qid, hashlib.md5(tgt.strip().encode()).hexdigest(), trc))
                if use_unaid_mix and idx % 8 == 0:
                    pu, tu, trc_u = _encode_pair(tok, _render_unaided(r), tgt_for_unaided, is_qwen3)
                    if not tu:
                        n_discarded_len += 1
                    else:
                        if trc_u:
                            n_trunc += 1
                        raw_slots.append((pu, tu, True, qid, hashlib.md5(tgt_for_unaided.strip().encode()).hexdigest(), trc_u))

            eff_bs = 8
            n_keep = (len(raw_slots) // eff_bs) * eff_bs
            n_discarded_trim = len(raw_slots) - n_keep
            kept = raw_slots[:n_keep]

            # Persist ACTUAL retained assisted target & prompt hashes AFTER tokenization & batch trimming!
            assisted_tgt_h = hashlib.sha256()
            prompt_h = hashlib.sha256()
            n_assisted_kept = 0
            n_unaided_kept = 0
            n_tok_in = 0
            n_tok_out = 0
            for pids, tids, is_u, qid, th, _ in kept:
                n_tok_in += len(pids)
                n_tok_out += len(tids)
                prompt_h.update(f"{qid}|{int(is_u)}|{tuple(pids)}\n".encode())
                if is_u:
                    n_unaided_kept += 1
                else:
                    n_assisted_kept += 1
                    assisted_tgt_h.update(f"{qid}|{th}\n".encode())

            actual_unaided_weight = n_unaided_kept / max(1, n_keep)
            n_epochs = 2
            updates = [kept[i : i + eff_bs] for i in range(0, len(kept), eff_bs)] * n_epochs

            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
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

            lr = 1e-4
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            n_steps = len(updates)
            warm = max(1, int(0.05 * n_steps))
            pad_id = tok.pad_token_id
            losses = []
            t_tr = time.time()
            for step, u in enumerate(updates):
                cur_lr = lr * (step + 1) / warm if step < warm else 0.1 * lr + 0.45 * lr * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                sl = 0.0
                for mb in (u[:4], u[4:]):
                    seqs = [x[0] + x[1] for x in mb]
                    lbls = [[-100] * len(x[0]) + x[1] for x in mb]
                    ml = max(len(x) for x in seqs)
                    inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=model.device)
                    am = torch.zeros((len(seqs), ml), dtype=torch.long, device=model.device)
                    lb_t = torch.full((len(seqs), ml), -100, dtype=torch.long, device=model.device)
                    for bi, (sq, lb) in enumerate(zip(seqs, lbls)):
                        inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                        am[bi, : len(sq)] = 1
                        lb_t[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long, device=model.device)
                    base_m = model.base_model.model
                    hid = base_m.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[:, :-1, :]
                    sh_l = lb_t[:, 1:]
                    ex_l = []
                    for bi in range(sh_l.shape[0]):
                        mr = sh_l[bi] != -100
                        if mr.any():
                            ex_l.append(torch.nn.functional.cross_entropy(base_m.lm_head(hid[bi, mr]).float(), sh_l[bi, mr]))
                    if ex_l:
                        loss = torch.stack(ex_l).mean() / 2.0
                        loss.backward()
                        sl += float(loss.item())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(sl)
                if (step + 1) % 50 == 0 or (step + 1) == n_steps:
                    print(f"  [{train_id}] step {step+1}/{n_steps} loss={np.mean(losses[-20:]):.4f} elapsed={(time.time()-t_tr)/60:.1f}m", flush=True)

            model.save_pretrained(str(adp_dir))
            adp_sha = sha256_file(adp_dir / "adapter_model.safetensors") if (adp_dir / "adapter_model.safetensors").exists() else ""
            train_stats = {
                "arm": arm,
                "regime": "real" if is_real_pool else ("cap" if is_cap_pool else "stress"),
                "run_tag": run_tag,
                "skipped_training": False,
                "train_bank_sha256": sha256_file(bank_tr_p),
                "code_sha256": sha256_file(Path(__file__)),
                "adapter_sha256": adp_sha,
                "init_adapter_digest": init_h.hexdigest(),
                "retained_assisted_target_digest": assisted_tgt_h.hexdigest(),
                "retained_prompt_digest": prompt_h.hexdigest(),
                "n_train_items_pool": len(train_items),
                "n_assisted_kept": n_assisted_kept,
                "n_unaided_kept": n_unaided_kept,
                "n_discarded_len": n_discarded_len,
                "n_discarded_trim": n_discarded_trim,
                "n_truncated": n_trunc,
                "n_epochs": n_epochs,
                "n_updates": n_steps,
                "eff_bs": eff_bs,
                "n_tok_in_epoch": n_tok_in,
                "n_tok_out_epoch": n_tok_out,
                "actual_unaided_loss_weight": round(actual_unaided_weight, 5),
                "loss_last_20": round(float(np.mean(losses[-20:])), 5),
                "train_secs": round(time.time() - t_tr, 2),
            }
            save_json(train_dir / "train_stats.json", train_stats, privacy_check=True, overwrite=True)

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    bank_ev = load_json(bank_ev_p)
    scores, priv = _eval_split(model, tok, bank_ev, is_qwen3, is_tag, run_id)
    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    pgen_sha = save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E9.1v2_TabMWP_Clean_Factorial_And_Lockbox",
            "run_id": run_id,
            "train_id": train_id,
            "model_key": model_key,
            "arm": arm,
            "seed": seed,
            "s1": s1,
            "s2": s2,
            "eval_split": eval_split,
            "eval_bank_sha256": sha256_file(bank_ev_p),
            "device": gpu_name,
            "train_stats": train_stats,
            "scores_sha256": scores_sha,
            "private_gen_sha256": pgen_sha,
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )


def check_run(run_id: str, allow_sealed: bool = False) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    eval_split = comp["eval_split"]
    _guard_sealed(eval_split, allow_sealed)
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    bpath = WORK_DIR / f"bank_{comp['s1']}_{comp['s2']}_{eval_split}.json"
    assert sha256_file(bpath) == comp["eval_bank_sha256"]
    bank = load_json(bpath)
    by_id = {r["id"]: r for r in bank}
    acc = {}
    for k, s_rows in scores.items():
        for sr, pr in zip(s_rows, priv[k]):
            assert sr["id"] == pr["id"]
            item = by_id[sr["id"]]
            assert int(num_matches(pr["text"], item["gold"])) == sr["correct"]
            assert int(is_echo(pr["text"], item)) == sr["echo"]
        acc[k] = round(100.0 * float(np.mean([x["correct"] for x in s_rows])), 3)
    save_json(
        out_dir / "checked.json",
        {"verified": True, "run_id": run_id, "eval_split": eval_split, "scores_sha256": comp["scores_sha256"], "acc_pct": acc, "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E9.1v2 check] VERIFIED {run_id}: {acc}", flush=True)


def report_split(eval_split: str, s1: str = "phi14", s2: str = "gr8", run_tag: str = "v2", seeds: List[int] = [131901, 131902, 131903], allow_sealed: bool = False) -> None:
    _guard_sealed(eval_split, allow_sealed)
    bank_sum = load_json(WORK_DIR / f"bank_{s1}_{s2}_{eval_split}_summary.json")
    checked_digests: Dict[str, str] = {}
    by_model: Dict[str, Any] = {}

    for m in ("o37", "qwen3"):
        arms_out: Dict[str, Any] = {}
        arm_scs: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        for a in ALL_ARMS:
            s_iter = [seeds[0]] if a == "base" else seeds
            for s in s_iter:
                rid = f"tabmwp_{run_tag}_{s1}_{s2}_{m}_{a}_s{s}__{eval_split}"
                if (RUN_DIR / rid / "checked.json").exists():
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    arm_scs[a][s] = load_json(RUN_DIR / rid / "scores.json")
            if not arm_scs[a]:
                continue
            sl = sorted(arm_scs[a].keys())
            scs = [arm_scs[a][s] for s in sl]
            fc = [r["cluster"] for r in scs[0]["ord_s1_first"]]
            cc = [r["cluster"] for r in scs[0]["conflict_wf"]]
            o1 = np.array([[r["correct"] for r in sc["ord_s1_first"]] for sc in scs], dtype=np.float64)
            o2 = np.array([[r["correct"] for r in sc["ord_s2_first"]] for sc in scs], dtype=np.float64)
            wf = np.array([[r["correct"] for r in sc["conflict_wf"]] for sc in scs], dtype=np.float64)
            wl = np.array([[r["correct"] for r in sc["conflict_wl"]] for sc in scs], dtype=np.float64)
            un = np.array([[r["correct"] for r in sc["unaided"]] for sc in scs], dtype=np.float64)
            un_echo = np.array([[r["echo"] for r in sc["unaided"]] for sc in scs], dtype=np.float64)
            len_o1 = np.mean([[r["char_len"] for r in sc["ord_s1_first"]] for sc in scs])
            c_s1 = np.mean([[r["match_s1_num"] for r in sc["conflict_wf"]] for sc in scs] + [[r["match_s1_num"] for r in sc["conflict_wl"]] for sc in scs])
            c_s2 = np.mean([[r["match_s2_num"] for r in sc["conflict_wf"]] for sc in scs] + [[r["match_s2_num"] for r in sc["conflict_wl"]] for sc in scs])
            arms_out[a] = {
                "seeds": sl,
                "deployment": deployment_metrics(o1, o2, fc, n_draws=10_000, seed=91901),
                "conflict_D_pos_pp": cluster_seed_bootstrap(wf - wl, cc, n_draws=10_000, seed=91902, tost_margin=3.0),
                "conflict_avg_acc_pct": round(50.0 * float(wf.mean() + wl.mean()), 2),
                "unaided_acc_pct": round(100.0 * float(un.mean()), 2),
                "unaided_echo_pct": round(100.0 * float(un_echo.mean()), 2),
                "mean_char_len": round(float(len_o1), 1),
                "conflict_match_s1_pct": round(100.0 * float(c_s1), 2),
                "conflict_match_s2_pct": round(100.0 * float(c_s2), 2),
            }
        # Paired factorial contrasts vs logged within each regime (real & cap)!
        contrasts: Dict[str, Any] = {}
        for reg_name, base_arm, others in (
            ("real", "logged_real", ("m1_redraw_real", "logged_mix_real", "m2_redraw_mix_real", "m4b_veraux_tag_real")),
            ("cap", "logged_cap", ("m1_redraw_cap", "logged_mix_cap", "m2_redraw_mix_cap", "m4b_veraux_tag_cap")),
        ):
            if base_arm not in arm_scs:
                continue
            for oa in others:
                cs = sorted(set(arm_scs[oa].keys()) & set(arm_scs[base_arm].keys()))
                if not cs:
                    continue
                fc = [r["cluster"] for r in arm_scs[base_arm][cs[0]]["ord_s1_first"]]
                a1 = 0.5 * (np.array([[r["correct"] for r in arm_scs[oa][s]["ord_s1_first"]] for s in cs]) + np.array([[r["correct"] for r in arm_scs[oa][s]["ord_s2_first"]] for s in cs]))
                a0 = 0.5 * (np.array([[r["correct"] for r in arm_scs[base_arm][s]["ord_s1_first"]] for s in cs]) + np.array([[r["correct"] for r in arm_scs[base_arm][s]["ord_s2_first"]] for s in cs]))
                u1 = np.array([[r["correct"] for r in arm_scs[oa][s]["unaided"]] for s in cs], dtype=np.float64)
                u0 = np.array([[r["correct"] for r in arm_scs[base_arm][s]["unaided"]] for s in cs], dtype=np.float64)
                r1 = np.minimum(np.array([[r["correct"] for r in arm_scs[oa][s]["ord_s1_first"]] for s in cs]), np.array([[r["correct"] for r in arm_scs[oa][s]["ord_s2_first"]] for s in cs]))
                r0 = np.minimum(np.array([[r["correct"] for r in arm_scs[base_arm][s]["ord_s1_first"]] for s in cs]), np.array([[r["correct"] for r in arm_scs[base_arm][s]["ord_s2_first"]] for s in cs]))
                contrasts[f"{oa}_minus_{base_arm}"] = {
                    "n_paired_seeds": len(cs),
                    "delta_A_pp": cluster_seed_bootstrap(a1 - a0, fc, scale=100.0, n_draws=10_000, seed=91911),
                    "delta_R_pp": cluster_seed_bootstrap(r1 - r0, fc, scale=100.0, n_draws=10_000, seed=91912),
                    "delta_unaided_pp": cluster_seed_bootstrap(u1 - u0, fc, scale=100.0, n_draws=10_000, seed=91913),
                }
        # Paired stress / OOD transfer contrast: first_stress vs last_stress (Delta_pos & H_deploy)!
        if "first_stress" in arm_scs and "last_stress" in arm_scs:
            cs = sorted(set(arm_scs["first_stress"].keys()) & set(arm_scs["last_stress"].keys()))
            if cs:
                fc = [r["cluster"] for r in arm_scs["first_stress"][cs[0]]["ord_s1_first"]]
                cc = [r["cluster"] for r in arm_scs["first_stress"][cs[0]]["conflict_wf"]]
                f_wf = np.array([[r["correct"] for r in arm_scs["first_stress"][s]["conflict_wf"]] for s in cs], dtype=np.float64)
                f_wl = np.array([[r["correct"] for r in arm_scs["first_stress"][s]["conflict_wl"]] for s in cs], dtype=np.float64)
                l_wf = np.array([[r["correct"] for r in arm_scs["last_stress"][s]["conflict_wf"]] for s in cs], dtype=np.float64)
                l_wl = np.array([[r["correct"] for r in arm_scs["last_stress"][s]["conflict_wl"]] for s in cs], dtype=np.float64)
                f_o1 = np.array([[r["correct"] for r in arm_scs["first_stress"][s]["ord_s1_first"]] for s in cs], dtype=np.float64)
                f_o2 = np.array([[r["correct"] for r in arm_scs["first_stress"][s]["ord_s2_first"]] for s in cs], dtype=np.float64)
                l_o1 = np.array([[r["correct"] for r in arm_scs["last_stress"][s]["ord_s1_first"]] for s in cs], dtype=np.float64)
                l_o2 = np.array([[r["correct"] for r in arm_scs["last_stress"][s]["ord_s2_first"]] for s in cs], dtype=np.float64)
                contrasts["first_stress_minus_last_stress"] = {
                    "n_paired_seeds": len(cs),
                    "Delta_pos_conflict_pp": cluster_seed_bootstrap(0.5 * ((f_wf - f_wl) - (l_wf - l_wl)), cc, scale=100.0, n_draws=10_000, seed=91921),
                    "H_deploy_gap_pp": cluster_seed_bootstrap(0.5 * ((f_o1 - f_o2) - (l_o1 - l_o2)), fc, scale=100.0, n_draws=10_000, seed=91922),
                }
        if arms_out:
            by_model[m] = {"arms": arms_out, "paired_contrasts": contrasts}

    card = {
        "experiment": f"E9.1v2_TabMWP_{run_tag}_{s1}_{s2}_{eval_split}",
        "script": "src/exp1319_e91_tabmwp_v2.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "bank_summary": bank_sum,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    assert_privacy_clean(card)
    p = OUT_DIR / f"summary_{run_tag}_{s1}_{s2}_{eval_split}.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / f"checked_{run_tag}_{s1}_{s2}_{eval_split}.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E9.1v2 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit-overlap", "draft", "build-bank", "train-eval", "check", "report"])
    ap.add_argument("--solver", default="phi14")
    ap.add_argument("--s1", default="phi14")
    ap.add_argument("--s2", default="gr8")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="qwen3")
    ap.add_argument("--arm", default="logged_real")
    ap.add_argument("--seed", type=int, default=131901)
    ap.add_argument("--seeds", default="131901,131902,131903")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--run-tag", default="v2")
    ap.add_argument("--frozen-adapter", default="")
    ap.add_argument("--allow-sealed-confirmatory", action="store_true")
    args = ap.parse_args()
    if args.cmd == "audit-overlap":
        audit_overlap()
    elif args.cmd == "draft":
        draft_solver(args.solver, args.split, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "build-bank":
        build_bank(args.s1, args.s2, args.split, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "train-eval":
        train_and_eval(
            args.model, args.arm, args.seed,
            s1=args.s1, s2=args.s2, eval_split=args.split,
            allow_sealed=args.allow_sealed_confirmatory,
            frozen_adapter=args.frozen_adapter, run_tag=args.run_tag,
        )
    elif args.cmd == "check":
        check_run(args.run_id, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "report":
        report_split(args.split, s1=args.s1, s2=args.s2, run_tag=args.run_tag, seeds=[int(x) for x in args.seeds.split(",")], allow_sealed=args.allow_sealed_confirmatory)


if __name__ == "__main__":
    main()
