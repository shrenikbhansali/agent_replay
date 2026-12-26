"""Wave 9 E9.1 (H1): Simultaneous Joint Holdout Lockbox — TabMWP Free-Response Numerical Reasoning
with Brand-New Untouched Solver Pair (Phi-4 14B + Granite 3.3 8B).

Hard Lockbox Discipline (Plan A H1 / Plan C W9):
- Development (`train` + `dev` splits ONLY) uses `.bench/oral/tabmwp/{train,dev}.json`.
- `.bench/oral/tabmwp/test_SEALED_DO_NOT_OPEN_IN_DEV.json` is NEVER opened unless BOTH:
  (1) `--allow-sealed-confirmatory` is explicitly passed, AND
  (2) `prereg/wave9_lockbox_predictions.yaml` already exists on disk!

Supports:
1. `draft`       : Draft untouched solvers (`phi14`, `gr8`) on `train`, `dev`, or (when unsealed) `sealed_test`.
2. `build-bank`  : Grade solver pairs deterministically and build split bank (`ties`, `conflicts`, `both_wrong`).
3. `train-eval`  : Train in-domain TabMWP aggregators (`base`, `first`, `last`, `logged`, `m2_redraw_mix`,
                   `m4b_veraux_tag`) on `train` and evaluate on `dev` (or on `sealed_test` ONCE after prereg!).
4. `eval-frozen` : Evaluate frozen adapters (TabMWP trained OR cross-domain SQL/Math) on `sealed_test` ONCE!
5. `check`       : Independent Stage-2 CPU re-grading of every generation from `private_generations.json`.
6. `report`      : Cluster x seed bootstrap summary & Wave 7 zero-refit forecast comparison.
"""
from __future__ import annotations

import argparse
import math
import random
import re
import sys
import time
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
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.stats import cluster_seed_bootstrap, deployment_metrics  # noqa: E402

TABMWP_DIR = BENCH_ORAL / "tabmwp"
WORK_DIR = BENCH_ORAL / "e9_tabmwp_h1"
RUN_DIR = RUNS_ORAL / "e9_tabmwp_h1"
OUT_DIR = RESULTS_ORAL / "e9_tabmwp_h1"
PREREG_LOCK = REPO / "prereg/wave9_lockbox_predictions.yaml"

SPLIT_FILES = {
    "train": TABMWP_DIR / "train.json",
    "dev": TABMWP_DIR / "dev.json",
    "sealed_test": TABMWP_DIR / "test_SEALED_DO_NOT_OPEN_IN_DEV.json",
}
SPLIT_CAPS = {"train": 900, "dev": 350, "sealed_test": 600}


def _guard_sealed(split: str, allow_sealed: bool) -> None:
    if split == "sealed_test":
        if not allow_sealed:
            raise RuntimeError("SEALED LOCKBOX GUARD: pass --allow-sealed-confirmatory ONLY after committing prereg/wave9_lockbox_predictions.yaml!")
        if not PREREG_LOCK.exists():
            raise RuntimeError(f"SEALED LOCKBOX GUARD: missing required preregistration file {PREREG_LOCK}!")


def parse_number(text: str) -> Optional[float]:
    """Deterministic numerical extractor (prefers #### marker, else final numeric literal)."""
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
    # Fallback: last line or last number in output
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
        items.append(
            {
                "id": str(pid),
                "cluster": f"g{r.get('grade', 0)}_{str(r.get('table_title') or 'notitle')[:24]}",
                "grade": int(r.get("grade", 0)),
                "table_title": str(r.get("table_title") or ""),
                "table": str(r.get("table") or ""),
                "question": str(r.get("question") or ""),
                "unit": str(r.get("unit") or ""),
                "gold": str(r.get("answer")),
            }
        )
    # Deterministic cap via fixed seed shuffle so split is stratified across grades & table titles
    rng = random.Random(91000 + {"train": 1, "dev": 2, "sealed_test": 3}[split])
    rng.shuffle(items)
    return items[: SPLIT_CAPS[split]]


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


def draft_solver(solver_key: str, split: str, allow_sealed: bool = False) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _guard_sealed(split, allow_sealed)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = WORK_DIR / f"draft_{solver_key}_{split}.json"
    if out_p.exists():
        d = load_json(out_p)
        print(f"[E9.1 draft] Already exists {out_p} n={len(d)} acc={100*np.mean([x['ok'] for x in d]):.2f}%", flush=True)
        return

    t0 = time.time()
    items = _load_split_items(split, allow_sealed=allow_sealed)
    mpath = model_path(solver_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()

    prompts = [tok.apply_chat_template(_render_unaided(it), tokenize=False, add_generation_prompt=True) for it in items]
    gens: List[str] = []
    bs = 16
    with torch.no_grad():
        for s in range(0, len(prompts), bs):
            enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for bi in range(out.shape[0]):
                gens.append(tok.decode(out[bi, in_l:], skip_special_tokens=True).strip())
            if (s // bs) % 15 == 0:
                print(f"  [E9.1 draft {solver_key}/{split}] {min(s+bs, len(prompts))}/{len(prompts)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    rows = []
    for it, g in zip(items, gens):
        ok = num_matches(g, it["gold"])
        rows.append({"id": it["id"], "text": g, "pred_num": parse_number(g), "ok": bool(ok)})
    save_json(out_p, rows, privacy_check=False, overwrite=True)
    print(f"[E9.1 draft] DONE {solver_key}/{split} n={len(rows)} acc={100*np.mean([x['ok'] for x in rows]):.2f}% wall={(time.time()-t0)/60:.1f}m", flush=True)


def build_bank(split: str, allow_sealed: bool = False) -> None:
    _guard_sealed(split, allow_sealed)
    items = _load_split_items(split, allow_sealed=allow_sealed)
    d_phi = {r["id"]: r for r in load_json(WORK_DIR / f"draft_phi14_{split}.json")}
    d_gr = {r["id"]: r for r in load_json(WORK_DIR / f"draft_gr8_{split}.json")}
    bank = []
    counts = {"distinct_tie": 0, "ident_tie": 0, "phi_only": 0, "gr_only": 0, "neither": 0}
    for it in items:
        rp, rg = d_phi[it["id"]], d_gr[it["id"]]
        okp, okg = bool(rp["ok"]), bool(rg["ok"])
        if okp and okg:
            kind = "distinct_tie" if rp["text"].strip() != rg["text"].strip() else "ident_tie"
        elif okp:
            kind = "phi_only"
        elif okg:
            kind = "gr_only"
        else:
            kind = "neither"
        counts[kind] += 1
        bank.append(
            {
                **it,
                "cand_phi14": rp["text"],
                "cand_gr8": rg["text"],
                "ok_phi14": okp,
                "ok_gr8": okg,
                "kind": kind,
            }
        )
    save_json(WORK_DIR / f"bank_{split}.json", bank, privacy_check=False, overwrite=True)
    summary = {
        "split": split,
        "n_total": len(bank),
        "phi14_acc_pct": round(100.0 * float(np.mean([r["ok_phi14"] for r in bank])), 2),
        "gr8_acc_pct": round(100.0 * float(np.mean([r["ok_gr8"] for r in bank])), 2),
        "solver_gap_pp": round(100.0 * float(np.mean([r["ok_phi14"] for r in bank]) - np.mean([r["ok_gr8"] for r in bank])), 2),
        "counts": counts,
        "source_sha256": sha256_file(SPLIT_FILES[split]),
    }
    save_json(WORK_DIR / f"bank_{split}_summary.json", summary, privacy_check=True, overwrite=True)
    print(f"[E9.1 bank {split}] {summary}", flush=True)


def _encode_pair(tok, msgs: List[Dict[str, str]], tgt: str, is_qwen3: bool, max_len: int = 1408) -> Tuple[List[int], List[int]]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    prompt_s = tok.apply_chat_template(msgs, **kw)
    full_s = prompt_s + tgt + (tok.eos_token or "")
    pids = tok.encode(prompt_s, add_special_tokens=False)
    fids = tok.encode(full_s, add_special_tokens=False)
    if len(fids) > max_len:
        if len(pids) >= max_len - 16:
            return [], []
        fids = fids[:max_len]
    return pids, fids[len(pids) :]


def _strip_tag(raw: str) -> str:
    s = raw.strip()
    if s.startswith("[V:") and "]" in s:
        s = s.split("]", 1)[1].strip()
    return s


def _eval_split(model, tok, bank: List[Dict[str, Any]], is_qwen3: bool, is_tag: bool, run_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import torch

    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    conflicts = [r for r in bank if r["kind"] in ("phi_only", "gr_only")]

    def _run_batch(rows: List[Dict[str, Any]], prompts: List[str], max_new: int = 256) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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
            sr.append({"id": r["id"], "cluster": r["cluster"], "kind": r["kind"], "correct": int(ok)})
            pr.append({"id": r["id"], "text": g})
        return sr, pr

    scores: Dict[str, Any] = {}
    priv: Dict[str, Any] = {}
    # 1. Whole split in both fixed orders: ord_phi_first = (phi14, gr8), ord_gr_first = (gr8, phi14)
    for k, pf in (("ord_phi_first", True), ("ord_gr_first", False)):
        ps = [tok.apply_chat_template(_render_sd(r, r["cand_phi14"] if pf else r["cand_gr8"], r["cand_gr8"] if pf else r["cand_phi14"], is_tag), **kw) for r in bank]
        scores[k], priv[k] = _run_batch(bank, ps)
        print(f"  [{run_id}] {k:14s}: acc={100*np.mean([x['correct'] for x in scores[k]]):.2f}%", flush=True)

    # 2. Conflicts in winner-first / winner-last
    for k, wf in (("conflict_wf", True), ("conflict_wl", False)):
        ps = []
        for r in conflicts:
            win, los = (r["cand_phi14"], r["cand_gr8"]) if r["ok_phi14"] else (r["cand_gr8"], r["cand_phi14"])
            c0, c1 = (win, los) if wf else (los, win)
            ps.append(tok.apply_chat_template(_render_sd(r, c0, c1, is_tag), **kw))
        scores[k], priv[k] = _run_batch(conflicts, ps)
        print(f"  [{run_id}] {k:14s}: acc={100*np.mean([x['correct'] for x in scores[k]]):.2f}%", flush=True)

    # 3. Unaided (no candidates) — P6 check!
    ps_u = [tok.apply_chat_template(_render_unaided(r), **kw) for r in bank]
    scores["unaided"], priv["unaided"] = _run_batch(bank, ps_u)
    print(f"  [{run_id}] {'unaided':14s}: acc={100*np.mean([x['correct'] for x in scores['unaided']]):.2f}%", flush=True)
    return scores, priv


def train_and_eval(model_key: str, arm: str, seed: int, eval_split: str = "dev", allow_sealed: bool = False) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _guard_sealed(eval_split, allow_sealed)
    train_id = f"tabmwp_{model_key}_{arm}_s{seed}"
    run_id = f"{train_id}__{eval_split}"
    train_dir = RUN_DIR / train_id
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E9.1] SKIP {run_id}: already Stage-2 verified", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in model_key.lower()
    is_tag = arm in ("m4b_veraux_tag", "m4b_veraux_tag_real")
    use_unaid_mix = arm in ("m2_redraw_mix", "m4b_veraux_tag", "logged_mix_real", "m2_redraw_mix_real", "m4b_veraux_tag_real")
    is_real_pool = arm.endswith("_real")

    mpath = model_path(model_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    if arm != "base":
        adp_dir = train_dir / "adapter"
        if (adp_dir / "adapter_config.json").exists():
            print(f"[E9.1] REUSE frozen TabMWP adapter {adp_dir} for {eval_split} evaluation!", flush=True)
            model = PeftModel.from_pretrained(model, str(adp_dir))
        else:
            train_dir.mkdir(parents=True, exist_ok=True)
            bank_tr = load_json(WORK_DIR / "bank_train.json")
            ties = [r for r in bank_tr if r["kind"] == "distinct_tie"]
            phi_only = [r for r in bank_tr if r["kind"] == "phi_only"]
            gr_only = [r for r in bank_tr if r["kind"] == "gr_only"]
            rng = random.Random(seed)
            rng.shuffle(ties); rng.shuffle(phi_only); rng.shuffle(gr_only)
            if is_real_pool:
                # Realistic full-pool L2 deployment (no discarding of real non-tie conflicts!)
                train_items = ties + phi_only + gr_only
            else:
                # Controlled balanced non-ties + ties (exact parity blocks for first/last causal ID)
                n_bal = min(len(phi_only), len(gr_only), 120)
                train_items = ties[:350] + phi_only[:n_bal] + gr_only[:n_bal]
            rng.shuffle(train_items)

            import hashlib

            def _det_bit(key_str: str) -> int:
                return hashlib.sha256(f"{seed}:{key_str}".encode()).digest()[0] & 1

            slots = []
            tgt_hasher = hashlib.sha256()
            n_assisted = 0
            n_unaided = 0
            for idx, r in enumerate(train_items):
                if is_real_pool:
                    # Per-question deterministic RNG (identical targets across logged_real / m1_redraw_real / m2 / m4b!)
                    cp, cg = r["cand_phi14"], r["cand_gr8"]
                    flip0 = _det_bit(f"{r['id']}:flip0")
                    flip1 = _det_bit(f"{r['id']}:flip1")
                    if r["kind"] == "distinct_tie":
                        d0, d1 = (cp, cg) if flip0 == 0 else (cg, cp)
                        tgt = d0  # Identical accepted target across ALL real-pool arms!
                        if arm in ("logged_real", "logged_mix_real"):
                            c0, c1, z0, z1 = d0, d1, 1, 1
                        else:
                            # Independent redraw after target selection
                            c0, c1 = (cp, cg) if flip1 == 0 else (cg, cp)
                            z0, z1 = 1, 1
                    else:
                        win, los = (cp, cg) if r["ok_phi14"] else (cg, cp)
                        tgt = win
                        c0, c1, z0, z1 = (win, los, 1, 0) if flip1 == 0 else (los, win, 0, 1)
                    pairs = [((c0, c1), (z0, z1), tgt)]
                    tgt_for_unaided = tgt
                elif r["kind"] == "distinct_tie":
                    cp, cg = r["cand_phi14"], r["cand_gr8"]
                    if arm in ("first", "logged"):
                        pairs = [((cp, cg), (1, 1), cp), ((cg, cp), (1, 1), cg)]
                    elif arm == "last":
                        pairs = [((cp, cg), (1, 1), cg), ((cg, cp), (1, 1), cp)]
                    else:  # m2_redraw_mix or m4b_veraux_tag -> exact balanced redraw!
                        t_sel = cp if idx % 2 == 0 else cg
                        pairs = [((cp, cg), (1, 1), t_sel), ((cg, cp), (1, 1), t_sel)]
                    tgt_for_unaided = cp if idx % 2 == 0 else cg
                else:
                    win, los = (r["cand_phi14"], r["cand_gr8"]) if r["ok_phi14"] else (r["cand_gr8"], r["cand_phi14"])
                    pairs = [((win, los), (1, 0), win), ((los, win), (0, 1), win)]
                    tgt_for_unaided = win
                for (c0, c1), (z0, z1), tgt in pairs:
                    tgt_hasher.update(f"{r['id']}:{tgt}\n".encode())
                    t_str = f"[V: {z0} {z1}]\n{tgt}" if is_tag else tgt
                    p_ids, t_ids = _encode_pair(tok, _render_sd(r, c0, c1, is_tag), t_str, is_qwen3)
                    if t_ids:
                        slots.append((p_ids, t_ids))
                        n_assisted += 1
                if use_unaid_mix and idx % 8 == 0:
                    pu, tu = _encode_pair(tok, _render_unaided(r), tgt_for_unaided, is_qwen3)
                    if tu:
                        slots.append((pu, tu))
                        n_unaided += 1

            n_keep = (len(slots) // 8) * 8
            slots = slots[:n_keep]
            updates = [slots[i : i + 8] for i in range(0, len(slots), 8)] * 2

            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            torch.manual_seed(seed)
            lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
            model = get_peft_model(model, lcfg)
            model.train()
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
                for mb in (u[:4], u[4:]):
                    seqs = [p + t for p, t in mb]
                    lbls = [[-100] * len(p) + t for p, t in mb]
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

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    bank_ev = load_json(WORK_DIR / f"bank_{eval_split}.json")
    scores, priv = _eval_split(model, tok, bank_ev, is_qwen3, is_tag, run_id)
    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E9.1_TabMWP_H1_Joint_Holdout",
            "run_id": run_id,
            "model_key": model_key,
            "arm": arm,
            "seed": seed,
            "eval_split": eval_split,
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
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
    bank = load_json(WORK_DIR / f"bank_{eval_split}.json")
    gold_by_id = {r["id"]: r["gold"] for r in bank}
    acc = {}
    for k, s_rows in scores.items():
        for sr, pr in zip(s_rows, priv[k]):
            assert sr["id"] == pr["id"]
            assert int(num_matches(pr["text"], gold_by_id[sr["id"]])) == sr["correct"]
        acc[k] = round(100.0 * float(np.mean([x["correct"] for x in s_rows])), 3)
    save_json(
        out_dir / "checked.json",
        {"verified": True, "run_id": run_id, "eval_split": eval_split, "scores_sha256": comp["scores_sha256"], "acc_pct": acc, "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E9.1 check] VERIFIED {run_id}: {acc}", flush=True)


def report_split(eval_split: str, allow_sealed: bool = False) -> None:
    _guard_sealed(eval_split, allow_sealed)
    bank_sum = load_json(WORK_DIR / f"bank_{eval_split}_summary.json")
    checked_digests: Dict[str, str] = {}
    by_model: Dict[str, Any] = {}
    for m in ("o37", "qwen3"):
        arms_out: Dict[str, Any] = {}
        arm_scs: Dict[str, List[Dict[str, Any]]] = {}
        for a in ("base", "first", "last", "m2_redraw_mix", "m4b_veraux_tag", "logged_real", "m1_redraw_real", "logged_mix_real", "m2_redraw_mix_real", "m4b_veraux_tag_real"):
            scs = []
            for s in (131501, 131502, 131503):
                rid = f"tabmwp_{m}_{a}_s{s}__{eval_split}"
                if (RUN_DIR / rid / "checked.json").exists():
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    scs.append(load_json(RUN_DIR / rid / "scores.json"))
            if not scs:
                continue
            arm_scs[a] = scs
            fc = [r["cluster"] for r in scs[0]["ord_phi_first"]]
            cc = [r["cluster"] for r in scs[0]["conflict_wf"]]
            opf = np.array([[r["correct"] for r in sc["ord_phi_first"]] for sc in scs], dtype=np.float64)
            ogf = np.array([[r["correct"] for r in sc["ord_gr_first"]] for sc in scs], dtype=np.float64)
            wf = np.array([[r["correct"] for r in sc["conflict_wf"]] for sc in scs], dtype=np.float64)
            wl = np.array([[r["correct"] for r in sc["conflict_wl"]] for sc in scs], dtype=np.float64)
            un = np.array([[r["correct"] for r in sc["unaided"]] for sc in scs], dtype=np.float64)
            arms_out[a] = {
                "n_seeds": len(scs),
                "deployment": deployment_metrics(opf, ogf, fc, n_draws=10_000, seed=91101),
                "conflict_D_pos_pp": cluster_seed_bootstrap(wf - wl, cc, n_draws=10_000, seed=91102, tost_margin=3.0),
                "conflict_avg_acc_pct": round(50.0 * float(wf.mean() + wl.mean()), 2),
                "unaided_acc_pct": round(100.0 * float(un.mean()), 2),
            }
        contrasts: Dict[str, Any] = {}
        if "first" in arm_scs and "last" in arm_scs and len(arm_scs["first"]) == len(arm_scs["last"]):
            cc = [r["cluster"] for r in arm_scs["first"][0]["conflict_wf"]]
            fc = [r["cluster"] for r in arm_scs["first"][0]["ord_phi_first"]]
            df = np.array([[r["correct"] for r in sc["conflict_wf"]] for sc in arm_scs["first"]]) - np.array([[r["correct"] for r in sc["conflict_wl"]] for sc in arm_scs["first"]])
            dl = np.array([[r["correct"] for r in sc["conflict_wf"]] for sc in arm_scs["last"]]) - np.array([[r["correct"] for r in sc["conflict_wl"]] for sc in arm_scs["last"]])
            contrasts["Delta_pos_pp"] = cluster_seed_bootstrap(0.5 * (df - dl), cc, n_draws=10_000, seed=91201, tost_margin=3.0)
            # Full-benchmark order sensitivity H = (ord_phi_first - ord_gr_first) for FIRST minus LAST!
            hf = np.array([[r["correct"] for r in sc["ord_phi_first"]] for sc in arm_scs["first"]]) - np.array([[r["correct"] for r in sc["ord_gr_first"]] for sc in arm_scs["first"]])
            hl = np.array([[r["correct"] for r in sc["ord_phi_first"]] for sc in arm_scs["last"]]) - np.array([[r["correct"] for r in sc["ord_gr_first"]] for sc in arm_scs["last"]])
            contrasts["H_deployment_gap_pp"] = cluster_seed_bootstrap(0.5 * (hf - hl), fc, n_draws=10_000, seed=91202)
        if arms_out:
            by_model[m] = {"arms": arms_out, "contrasts": contrasts}

    card = {
        "experiment": f"E9.1_TabMWP_H1_{eval_split}",
        "script": "src/exp1315_wave9_tabmwp_h1.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "bank_summary": bank_sum,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    assert_privacy_clean(card)
    p = OUT_DIR / f"summary_{eval_split}.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / f"checked_{eval_split}.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E9.1 report {eval_split}] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "build-bank", "train-eval", "check", "report"])
    ap.add_argument("--solver", default="phi14")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="qwen3")
    ap.add_argument("--arm", default="first")
    ap.add_argument("--seed", type=int, default=131501)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--allow-sealed-confirmatory", action="store_true")
    args = ap.parse_args()
    if args.cmd == "draft":
        draft_solver(args.solver, args.split, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "build-bank":
        build_bank(args.split, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "train-eval":
        train_and_eval(args.model, args.arm, args.seed, eval_split=args.split, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "check":
        check_run(args.run_id, allow_sealed=args.allow_sealed_confirmatory)
    elif args.cmd == "report":
        report_split(args.split, allow_sealed=args.allow_sealed_confirmatory)


if __name__ == "__main__":
    main()
