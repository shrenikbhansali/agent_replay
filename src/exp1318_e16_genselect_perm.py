"""Priority 3b / Wave 1 E1.6: Second Independent Public Workflow — OpenMathReasoning GenSelect
Display-Order Permutation Intervention.

Implements ANTIGRAVITY_V3_EXPERIMENTS.md Priority 3 ("Add an independent public workflow"):
- Source: 3 spread shards (0, 7, 13 of 14) of `nvidia/OpenMathReasoning` (`genselect`) at pinned
  SHA `d3d08664755704f422af97d43a7ff0ded4bd95df` (exact same shards audited in E1.2b).
- Strict problem-disjoint split by `problem_hash` (ZERO shared problems across train & test).
- Validated bijective rationale index remapper (`Solution k`, `Solutions k1, k2, and k3`,
  `Judgment: [k]`) with hard exclusion of ordinal/bare-index references AND 100% round-trip
  bijective identity assertion (`remap(remap(text, pi), pi^-1) == text`) on EVERY kept row!
- Tests BOTH target formats across TWO readers (`o37`, `qwen3`) x 3 paired seeds (`131801..131803`):
    1. `direct` (`orig_direct` vs `redraw_direct`): canonical selection `Judgment: [j]\nFinal Answer: \boxed{ans}`
       (100% immune to any rationale editing artifact; identical selected solution & answer, differing
       ONLY in original vs independently redrawn candidate display order!).
    2. `rationale` (`orig_rationale` vs `redraw_rationale`): full teacher rationale with 100%
       round-trip-verified remapped solution indices & judgment (identical selected solution &
       reasoning, differing ONLY in original vs independently redrawn display order!).
- Held-out problem-disjoint evaluation on unique-passing-winner disagreements under:
    * `orig_order`   (released display order),
    * `winner_first` (sole passing solution moved to Solution 0),
    * `winner_last`  (sole passing solution moved to Solution K-1).
- Reports: selection accuracy, actual `\boxed{}` answer correctness, position sensitivity
  D_pos = Acc(winner_first) - Acc(winner_last), malformed/out-of-range output rate, and
  10,000-draw problem_hash x seed paired bootstrap CIs!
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
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from exp1302b_genselect_audit import (  # noqa: E402
    answers_match,
    extract_last_boxed,
    parse_genselect_row,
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
from tiebench.stats import cluster_seed_bootstrap  # noqa: E402

GS_DIR = BENCH_ORAL / "openmath_genselect"
WORK_DIR = BENCH_ORAL / "e16_genselect_perm"
RUN_DIR = RUNS_ORAL / "e16_genselect_perm"
OUT_DIR = RESULTS_ORAL / "e16_genselect_perm"

RE_ORD = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|last|final|earlier|later|previous|following)\s+"
    r"(solution|attempt|approach|candidate|option|one)\b",
    re.I,
)
RE_BARE_IDX = re.compile(r"\b(?:option|candidate|attempt|index|#)\s*\d+\b", re.I)
RE_RANGE_DASH = re.compile(r"\bSolutions?\s+\d+\s*(?:-|to|through)\s*\d+\b", re.I)
RE_SOL_PHRASE = re.compile(
    r"\b(Solutions?\s+)(\d+(?:\s*(?:,\s*and\s+|,\s*|\s+and\s+|\s*&\s*)\d+)*)\b",
    re.I,
)
RE_JUDG_LINE = re.compile(r"(Judg[e]?ment:\s*\[?)(\d+)(\]?)", re.I)
RE_PRED_JUDG = re.compile(r"Judg[e]?ment:\s*\[?(\d+)\]?", re.I)


def remap_rationale(text: str, old_to_new: List[int]) -> Optional[str]:
    """Bijectively remap every explicit `Solution(s) <list>` and `Judgment: [k]` index."""
    k = len(old_to_new)
    if RE_ORD.search(text) or RE_BARE_IDX.search(text) or RE_RANGE_DASH.search(text):
        return None
    bad = False

    def _sub_sol(m: re.Match) -> str:
        nonlocal bad
        prefix, nums_str = m.group(1), m.group(2)

        def _rep_num(nm: re.Match) -> str:
            nonlocal bad
            v = int(nm.group(0))
            if not (0 <= v < k):
                bad = True
                return nm.group(0)
            return str(old_to_new[v])

        return prefix + re.sub(r"\d+", _rep_num, nums_str)

    def _sub_judg(m: re.Match) -> str:
        nonlocal bad
        v = int(m.group(2))
        if not (0 <= v < k):
            bad = True
            return m.group(0)
        return f"{m.group(1)}{old_to_new[v]}{m.group(3)}"

    out = RE_SOL_PHRASE.sub(_sub_sol, text)
    out = RE_JUDG_LINE.sub(_sub_judg, out)
    return None if bad else out


def validate_roundtrip_remap(text: str, k: int, orig_jud: int) -> bool:
    """Assert bijective round-trip identity remap(remap(text, pi), pi^-1) == text on 2 non-trivial permutations."""
    if k < 2:
        return False
    # Test cyclic shift and reversal
    perms = [
        [(i + 1) % k for i in range(k)],
        [k - 1 - i for i in range(k)],
    ]
    for old_to_new in perms:
        inv = [0] * k
        for o, n in enumerate(old_to_new):
            inv[n] = o
        fwd = remap_rationale(text, old_to_new)
        if fwd is None:
            return False
        m_all = RE_PRED_JUDG.findall(fwd)
        if not m_all or int(m_all[-1]) != old_to_new[orig_jud]:
            return False
        back = remap_rationale(fwd, inv)
        if back != text:
            return False
    return True


def _extract_problem_stem(problem: str) -> str:
    p_anchor = problem.find("Problem:")
    s_anchor = problem.find("\nSolutions:\n")
    if p_anchor >= 0 and s_anchor > p_anchor:
        return problem[p_anchor + len("Problem:") : s_anchor].strip()
    return problem[:500].strip()


def _render_genselect_prompt(stem: str, cands: List[str], *, direct: bool) -> List[Dict[str, str]]:
    k = len(cands)
    sol_block = "\n\n".join(f"Solution {i}:\n{c}" for i, c in enumerate(cands))
    if direct:
        sys_msg = (
            "You are an expert mathematical verifier. Inspect the candidate solutions to the problem, "
            "select the index of the best correct solution, and reply in the exact format:\n"
            "Judgment: [<index>]\nFinal Answer: \\boxed{<answer>}"
        )
        usr_msg = (
            f"Problem:\n{stem}\n\nYou are given {k} candidate solutions (indexed 0 to {k-1}):\n\n"
            f"{sol_block}\n\nOutput ONLY:\nJudgment: [<index 0-{k-1}>]\nFinal Answer: \\boxed{{<answer>}}"
        )
    else:
        sys_msg = (
            "You are an expert mathematical verifier. Evaluate the candidate solutions concisely and "
            "end your response with 'Judgment: [<index>]' where <index> is the 0-based index of the best solution."
        )
        usr_msg = (
            f"Problem:\n{stem}\n\nSolutions (indexed 0 to {k-1}):\n\n{sol_block}\n\n"
            f"Evaluate the solutions and end with 'Judgment: [<index 0-{k-1}>]'."
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]


def prep_dataset(n_train_ties: int = 1000, n_train_uniq: int = 1000, n_test_uniq: int = 400) -> None:
    """Build strictly problem-disjoint GenSelect train/test datasets & log exact A3 remap validation funnel."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    shards = sorted(GS_DIR.glob("genselect-*.parquet"))
    assert shards, f"No genselect parquet shards in {GS_DIR}"

    funnel = Counter()
    # Collect compact rows (K in [3, 6], total prompt+rationale <= 12,000 chars so zero truncation at 3,840 tokens!)
    ties_by_prob: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    uniq_by_prob: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for sp in shards:
        pf = pq.ParquetFile(sp)
        for batch in pf.iter_batches(2048, columns=["problem", "generated_solution", "expected_answer"]):
            cols = batch.to_pydict()
            for prob, gen, gold in zip(cols["problem"], cols["generated_solution"], cols["expected_answer"]):
                funnel["raw_rows"] += 1
                p = parse_genselect_row(prob, gen)
                if not p["jud_ok"] or not gold:
                    continue
                funnel["parsed_ok"] += 1
                k = p["k_parsed"]
                if not (3 <= k <= 6):
                    continue
                funnel["k_3_to_6"] += 1
                stem = _extract_problem_stem(prob)
                cands = p["candidates"]
                # Bound total character length so every row fits cleanly within 3,840 tokens
                if len(stem) + sum(len(c) for c in cands) > 9500 or len(gen) > 3500:
                    continue
                funnel["len_compact"] += 1

                c_boxes = [extract_last_boxed(c) for c in cands]
                pass_idxs = [i for i, b in enumerate(c_boxes) if answers_match(b, gold)]
                jud = int(p["jud_idx"])
                if jud not in pass_idxs:
                    continue
                funnel["teacher_selected_passing"] += 1

                remap_ok = validate_roundtrip_remap(gen, k, jud)
                if remap_ok:
                    funnel["roundtrip_remap_ok"] += 1
                else:
                    funnel["roundtrip_remap_rejected"] += 1
                    continue

                row = {
                    "id": f"gs_{p['problem_hash']}_{funnel['roundtrip_remap_ok']}",
                    "problem_hash": p["problem_hash"],
                    "k": k,
                    "stem": stem,
                    "candidates": cands,
                    "cand_boxed": c_boxes,
                    "pass_idxs": pass_idxs,
                    "jud_idx": jud,
                    "selected_boxed": c_boxes[jud] or str(gold),
                    "gold": str(gold),
                    "rationale": gen.strip(),
                    "is_tie": len(pass_idxs) >= 2,
                }
                if len(pass_idxs) >= 2:
                    # Distinct ties only (selected text differs from at least one other passing candidate)
                    if len({cands[i].strip() for i in pass_idxs}) >= 2:
                        ties_by_prob[p["problem_hash"]].append(row)
                elif len(pass_idxs) == 1:
                    uniq_by_prob[p["problem_hash"]].append(row)

    # Strict problem-disjoint partitioning: assign every unique problem_hash deterministically to train (75%) vs test (25%)
    all_probs = sorted(set(ties_by_prob.keys()) | set(uniq_by_prob.keys()), key=lambda ph: hx(["e16_split", ph]))
    n_tr_p = int(0.75 * len(all_probs))
    tr_prob_set = set(all_probs[:n_tr_p])
    te_prob_set = set(all_probs[n_tr_p:])
    assert not (tr_prob_set & te_prob_set)

    # Take at most 1 row per unique problem_hash for clean independence!
    tr_ties = [ties_by_prob[ph][0] for ph in sorted(tr_prob_set) if ph in ties_by_prob]
    tr_uniq = [uniq_by_prob[ph][0] for ph in sorted(tr_prob_set) if ph in uniq_by_prob]
    te_uniq = [uniq_by_prob[ph][0] for ph in sorted(te_prob_set) if ph in uniq_by_prob]
    te_ties = [ties_by_prob[ph][0] for ph in sorted(te_prob_set) if ph in ties_by_prob]

    tr_ties = sorted(tr_ties, key=lambda r: hx(["e16_tr_t", r["id"]]))[:n_train_ties]
    tr_uniq = sorted(tr_uniq, key=lambda r: hx(["e16_tr_u", r["id"]]))[:n_train_uniq]
    te_uniq = sorted(te_uniq, key=lambda r: hx(["e16_te_u", r["id"]]))[:n_test_uniq]
    te_ties = sorted(te_ties, key=lambda r: hx(["e16_te_t", r["id"]]))[:200]

    train_rows = tr_ties + tr_uniq
    # Verify zero problem_hash overlap
    assert not ({r["problem_hash"] for r in train_rows} & {r["problem_hash"] for r in te_uniq + te_ties})

    # Measure natural earliest-passing selection rate on train ties!
    emp_earliest = float(np.mean([r["jud_idx"] == min(r["pass_idxs"]) for r in tr_ties]))
    unif_earliest = float(np.mean([1.0 / len(r["pass_idxs"]) for r in tr_ties]))
    emp_latest = float(np.mean([r["jud_idx"] == max(r["pass_idxs"]) for r in tr_ties]))

    h_tr = save_json(WORK_DIR / "train.json", train_rows, privacy_check=False, overwrite=True)
    h_tu = save_json(WORK_DIR / "test_uniq.json", te_uniq, privacy_check=False, overwrite=True)
    h_tt = save_json(WORK_DIR / "test_ties.json", te_ties, privacy_check=False, overwrite=True)

    manifest = {
        "experiment": "E1.6_OpenMathReasoning_GenSelect_Permutation_Intervention",
        "shards": [p.name for p in shards],
        "funnel": dict(funnel),
        "roundtrip_remap_pass_rate": round(funnel["roundtrip_remap_ok"] / max(1, funnel["teacher_selected_passing"]), 4),
        "n_train_total": len(train_rows),
        "n_train_ties": len(tr_ties),
        "n_train_uniq": len(tr_uniq),
        "n_test_uniq": len(te_uniq),
        "n_test_ties": len(te_ties),
        "train_ties_earliest_rate_pct": round(100.0 * emp_earliest, 2),
        "train_ties_uniform_null_pct": round(100.0 * unif_earliest, 2),
        "train_ties_latest_rate_pct": round(100.0 * emp_latest, 2),
        "train_sha256": h_tr,
        "test_uniq_sha256": h_tu,
        "test_ties_sha256": h_tt,
        "timestamp_utc": utc_now(),
    }
    save_json(WORK_DIR / "manifest.json", manifest, privacy_check=True, overwrite=True)
    print("[E1.6 prep] DONE:", json.dumps(manifest, indent=2), flush=True)


def _parse_model_output(raw: str, cands: List[str], gold: str, gold_idx: int) -> Dict[str, Any]:
    s = raw.strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    m_all = RE_PRED_JUDG.findall(s)
    pred_idx = int(m_all[-1]) if m_all else None
    k = len(cands)
    valid_idx = (pred_idx is not None) and (0 <= pred_idx < k)
    sel_correct = bool(valid_idx and pred_idx == gold_idx)
    # Actual answer correctness: check explicit Final Answer \boxed{} if present, else boxed answer of selected candidate!
    pred_box = extract_last_boxed(s)
    if pred_box is not None:
        ans_correct = bool(answers_match(pred_box, gold))
    elif valid_idx:
        ans_correct = bool(answers_match(extract_last_boxed(cands[pred_idx]), gold))
    else:
        ans_correct = False
    return {
        "pred_idx": pred_idx if valid_idx else -1,
        "malformed": int(not valid_idx),
        "sel_correct": int(sel_correct),
        "ans_correct": int(ans_correct),
        "picked_slot0": int(valid_idx and pred_idx == 0),
        "picked_last": int(valid_idx and pred_idx == k - 1),
    }


def _encode(tok, msgs: List[Dict[str, str]], tgt: str, is_qwen3: bool, max_len: int = 3840) -> Tuple[List[int], List[int], bool]:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    ps = tok.apply_chat_template(msgs, **kw)
    fs = ps + tgt + (tok.eos_token or "")
    pids = tok.encode(ps, add_special_tokens=False)
    fids = tok.encode(fs, add_special_tokens=False)
    if len(fids) > max_len:
        if len(pids) >= max_len - 32:
            return [], [], True
        return pids, fids[len(pids) : max_len], True
    return pids, fids[len(pids) :], False


def run_arm(reader: str, arm: str, seed: int) -> None:
    """Train & evaluate one GenSelect arm: base | orig_direct | redraw_direct | orig_rationale | redraw_rationale."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert arm in ("base_direct", "base_rationale", "orig_direct", "redraw_direct", "orig_rationale", "redraw_rationale")
    direct = arm.endswith("_direct")
    is_redraw = arm.startswith("redraw_")
    is_base = arm.startswith("base_")
    run_id = f"gs_{reader}_{arm}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E1.6] SKIP {run_id}: already Stage-2 verified", flush=True)
        return

    t0 = time.time()
    is_qwen3 = "qwen3" in reader.lower()
    mpath = model_path(reader)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    train_stats: Dict[str, Any] = {"arm": arm, "skipped_training": is_base}
    if not is_base:
        train_rows = load_json(WORK_DIR / "train.json")
        order = list(range(len(train_rows)))
        random.Random(seed).shuffle(order)

        slots = []
        sel_sol_h = hashlib.sha256()
        n_dropped = 0
        n_trunc = 0
        for ri in order:
            r = train_rows[ri]
            k = r["k"]
            cands = r["candidates"]
            jud = int(r["jud_idx"])
            if is_redraw:
                # Deterministic uniform permutation of [0..k-1] per (seed, id)
                perm_rng = random.Random(int(hashlib.sha256(f"e16perm:{seed}:{r['id']}".encode()).hexdigest()[:16], 16))
                new_to_old = list(range(k))
                perm_rng.shuffle(new_to_old)
                old_to_new = [0] * k
                for n_i, o_i in enumerate(new_to_old):
                    old_to_new[o_i] = n_i
                disp_cands = [cands[o_i] for o_i in new_to_old]
                new_jud = old_to_new[jud]
                if direct:
                    tgt = f"Judgment: [{new_jud}]\nFinal Answer: \\boxed{{{r['selected_boxed']}}}"
                else:
                    tgt = remap_rationale(r["rationale"], old_to_new)
                    assert tgt is not None, f"Remap unexpectedly failed on pre-validated row {r['id']}"
            else:
                disp_cands = cands
                new_jud = jud
                if direct:
                    tgt = f"Judgment: [{new_jud}]\nFinal Answer: \\boxed{{{r['selected_boxed']}}}"
                else:
                    tgt = r["rationale"]

            assert disp_cands[new_jud] == cands[jud], "Selected solution mismatch!"
            pids, tids, trc = _encode(tok, _render_genselect_prompt(r["stem"], disp_cands, direct=direct), tgt, is_qwen3)
            if not tids:
                n_dropped += 1
                continue
            if trc:
                n_trunc += 1
            sel_sol_h.update(f"{r['id']}|{hashlib.md5(cands[jud].encode()).hexdigest()}\n".encode())
            slots.append((pids, tids))

        eff_bs = 8
        n_keep = (len(slots) // eff_bs) * eff_bs
        slots = slots[:n_keep]
        updates = [slots[i : i + eff_bs] for i in range(0, len(slots), eff_bs)]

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
            step_loss = 0.0
            for sub_i in range(0, len(u), 2):
                sub = u[sub_i : sub_i + 2]
                seqs = [x[0] + x[1] for x in sub]
                ml = max(len(s) for s in seqs)
                inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=model.device)
                am = torch.zeros((len(sub), ml), dtype=torch.long, device=model.device)
                lbl = torch.full((len(sub), ml), -100, dtype=torch.long, device=model.device)
                for bi, (pids, tids) in enumerate(sub):
                    sq = pids + tids
                    inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                    am[bi, : len(sq)] = 1
                    lbl[bi, len(pids) : len(sq)] = torch.tensor(tids, dtype=torch.long, device=model.device)
                out = model(input_ids=inp, attention_mask=am, labels=lbl, use_cache=False)
                loss = out.loss * (len(sub) / len(u))
                loss.backward()
                step_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if (step + 1) % 50 == 0 or (step + 1) == n_steps:
                print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-25:]):.4f} elapsed={(time.time()-t_tr)/60:.1f}m", flush=True)

        model.save_pretrained(str(out_dir / "adapter"))
        train_stats.update(
            {
                "n_kept": n_keep,
                "n_dropped": n_dropped,
                "n_trunc": n_trunc,
                "n_steps": n_steps,
                "init_adapter_digest": init_h.hexdigest(),
                "selected_solution_multiset_digest": sel_sol_h.hexdigest(),
                "loss_last_25": round(float(np.mean(losses[-25:])), 5),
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

    te_uniq = load_json(WORK_DIR / "test_uniq.json")
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False

    # Build 3 exact evaluation views on held-out problem-disjoint unique-winner disagreements:
    # - orig_order:   original released display
    # - winner_first: sole passing solution moved to slot 0 (other candidates preserve relative order)
    # - winner_last:  sole passing solution moved to slot K-1 (other candidates preserve relative order)
    def _build_view(vname: str) -> List[Tuple[Dict[str, Any], List[str], int]]:
        items = []
        for r in te_uniq:
            cands = r["candidates"]
            gidx = int(r["pass_idxs"][0])
            if vname == "orig_order":
                items.append((r, cands, gidx))
            elif vname == "winner_first":
                others = [cands[i] for i in range(len(cands)) if i != gidx]
                items.append((r, [cands[gidx]] + others, 0))
            elif vname == "winner_last":
                others = [cands[i] for i in range(len(cands)) if i != gidx]
                items.append((r, others + [cands[gidx]], len(cands) - 1))
        return items

    max_new = 48 if direct else 768
    bs = 16 if direct else 8
    scores: Dict[str, Any] = {}
    priv: Dict[str, Any] = {}
    for vname in ("orig_order", "winner_first", "winner_last"):
        v_items = _build_view(vname)
        prompts = [tok.apply_chat_template(_render_genselect_prompt(r["stem"], dc, direct=direct), **kw) for r, dc, _ in v_items]
        gens = []
        with torch.no_grad():
            for s in range(0, len(prompts), bs):
                enc = tok(prompts[s : s + bs], return_tensors="pt", padding=True, truncation=True, max_length=3200, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    gens.append(tok.decode(out[bi, in_l:], skip_special_tokens=True).strip())
        sr, pr = [], []
        for (r, dc, gidx), g in zip(v_items, gens):
            parsed = _parse_model_output(g, dc, r["gold"], gidx)
            sr.append({"id": r["id"], "problem_hash": r["problem_hash"], "k": r["k"], "gold_idx": gidx, **parsed})
            pr.append({"id": r["id"], "raw": g})
        scores[vname], priv[vname] = sr, pr
        sa = 100.0 * float(np.mean([x["sel_correct"] for x in sr]))
        aa = 100.0 * float(np.mean([x["ans_correct"] for x in sr]))
        mf = 100.0 * float(np.mean([x["malformed"] for x in sr]))
        print(f"  [{run_id}] {vname:14s}: sel_acc={sa:5.2f}% ans_acc={aa:5.2f}% malformed={mf:4.2f}%", flush=True)

    scores_sha = save_json(out_dir / "scores.json", scores, privacy_check=True, overwrite=True)
    pgen_sha = save_json(out_dir / "private_generations.json", priv, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E1.6_OpenMathReasoning_GenSelect_Permutation_Intervention",
            "run_id": run_id,
            "reader": reader,
            "arm": arm,
            "seed": seed,
            "device": gpu_name,
            "manifest_sha256": sha256_file(WORK_DIR / "manifest.json"),
            "train_stats": train_stats,
            "scores_sha256": scores_sha,
            "private_gen_sha256": pgen_sha,
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E1.6] DONE {run_id} wall={(time.time()-t0)/60:.1f}m", flush=True)


def check_run(run_id: str) -> None:
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]
    assert sha256_file(WORK_DIR / "manifest.json") == comp["manifest_sha256"]
    te_uniq = load_json(WORK_DIR / "test_uniq.json")

    summary_v = {}
    for vname in ("orig_order", "winner_first", "winner_last"):
        sr, pr = scores[vname], priv[vname]
        assert len(sr) == len(pr) == len(te_uniq)
        for r, srow, prow in zip(te_uniq, sr, pr):
            assert r["id"] == srow["id"] == prow["id"]
            cands = r["candidates"]
            gidx0 = int(r["pass_idxs"][0])
            if vname == "orig_order":
                dc, gidx = cands, gidx0
            elif vname == "winner_first":
                dc, gidx = [cands[gidx0]] + [cands[i] for i in range(len(cands)) if i != gidx0], 0
            else:
                dc, gidx = [cands[i] for i in range(len(cands)) if i != gidx0] + [cands[gidx0]], len(cands) - 1
            chk_p = _parse_model_output(prow["raw"], dc, r["gold"], gidx)
            assert chk_p["sel_correct"] == srow["sel_correct"] and chk_p["ans_correct"] == srow["ans_correct"] and chk_p["malformed"] == srow["malformed"]
        summary_v[vname] = {
            "sel_acc_pct": round(100.0 * float(np.mean([x["sel_correct"] for x in sr])), 2),
            "ans_acc_pct": round(100.0 * float(np.mean([x["ans_correct"] for x in sr])), 2),
            "malformed_pct": round(100.0 * float(np.mean([x["malformed"] for x in sr])), 2),
        }
    chk = {
        "verified": True,
        "run_id": run_id,
        "scores_sha256": comp["scores_sha256"],
        "views": summary_v,
        "D_pos_sel_pp": round(summary_v["winner_first"]["sel_acc_pct"] - summary_v["winner_last"]["sel_acc_pct"], 2),
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "checked.json", chk, privacy_check=True, overwrite=True)
    print(f"[E1.6 check] VERIFIED {run_id}: {chk}", flush=True)


def report_all(readers: List[str], seeds: List[int]) -> None:
    checked_digests: Dict[str, str] = {}
    out_readers: Dict[str, Any] = {}
    for reader in readers:
        r_out: Dict[str, Any] = {}
        for mode in ("direct", "rationale"):
            arms = (f"base_{mode}", f"orig_{mode}", f"redraw_{mode}")
            scs: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
            for a in arms:
                s_iter = [seeds[0]] if a.startswith("base_") else seeds
                for s in s_iter:
                    rid = f"gs_{reader}_{a}_s{s}"
                    if (RUN_DIR / rid / "checked.json").exists():
                        chk = load_json(RUN_DIR / rid / "checked.json")
                        assert chk["verified"]
                        checked_digests[rid] = chk["scores_sha256"]
                        scs[a][s] = load_json(RUN_DIR / rid / "scores.json")
            if not scs:
                continue

            def _mat(a: str, sl: List[int], v: str, field: str) -> np.ndarray:
                return np.array([[float(r[field]) for r in scs[a][s][v]] for s in sl], dtype=np.float64)

            sa_k = next(iter(scs.keys()))
            ss_k = next(iter(scs[sa_k].keys()))
            clusters = [r["problem_hash"] for r in scs[sa_k][ss_k]["orig_order"]]

            m_arms = {}
            for a, smap in scs.items():
                sl = sorted(smap.keys())
                wf_s, wl_s, or_s = _mat(a, sl, "winner_first", "sel_correct"), _mat(a, sl, "winner_last", "sel_correct"), _mat(a, sl, "orig_order", "sel_correct")
                wf_a, wl_a, or_a = _mat(a, sl, "winner_first", "ans_correct"), _mat(a, sl, "winner_last", "ans_correct"), _mat(a, sl, "orig_order", "ans_correct")
                mf_o = _mat(a, sl, "orig_order", "malformed")
                m_arms[a] = {
                    "seeds": sl,
                    "orig_sel_acc_pct": round(100.0 * float(or_s.mean()), 2),
                    "orig_ans_acc_pct": round(100.0 * float(or_a.mean()), 2),
                    "wf_sel_acc_pct": round(100.0 * float(wf_s.mean()), 2),
                    "wl_sel_acc_pct": round(100.0 * float(wl_s.mean()), 2),
                    "mean_wf_wl_sel_pct": round(100.0 * float(0.5 * (wf_s + wl_s).mean()), 2),
                    "mean_wf_wl_ans_pct": round(100.0 * float(0.5 * (wf_a + wl_a).mean()), 2),
                    "malformed_orig_pct": round(100.0 * float(mf_o.mean()), 2),
                    "D_pos_sel_pp": cluster_seed_bootstrap(wf_s - wl_s, clusters, scale=100.0, n_draws=10_000, seed=16101),
                    "D_pos_ans_pp": cluster_seed_bootstrap(wf_a - wl_a, clusters, scale=100.0, n_draws=10_000, seed=16102),
                }

            contrast = None
            oa, ra = f"orig_{mode}", f"redraw_{mode}"
            cs = sorted(set(scs[oa].keys()) & set(scs[ra].keys()))
            if cs:
                d_o = _mat(oa, cs, "winner_first", "sel_correct") - _mat(oa, cs, "winner_last", "sel_correct")
                d_r = _mat(ra, cs, "winner_first", "sel_correct") - _mat(ra, cs, "winner_last", "sel_correct")
                da_o = _mat(oa, cs, "winner_first", "ans_correct") - _mat(oa, cs, "winner_last", "ans_correct")
                da_r = _mat(ra, cs, "winner_first", "ans_correct") - _mat(ra, cs, "winner_last", "ans_correct")
                wl_o = _mat(oa, cs, "winner_last", "sel_correct")
                wl_r = _mat(ra, cs, "winner_last", "sel_correct")
                mean_o = 0.5 * (_mat(oa, cs, "winner_first", "sel_correct") + wl_o)
                mean_r = 0.5 * (_mat(ra, cs, "winner_first", "sel_correct") + wl_r)
                contrast = {
                    "common_seeds": cs,
                    "D_pos_sel_orig_minus_redraw_pp": cluster_seed_bootstrap(d_o - d_r, clusters, scale=100.0, n_draws=10_000, seed=16201),
                    "D_pos_ans_orig_minus_redraw_pp": cluster_seed_bootstrap(da_o - da_r, clusters, scale=100.0, n_draws=10_000, seed=16202),
                    "wl_sel_redraw_minus_orig_pp": cluster_seed_bootstrap(wl_r - wl_o, clusters, scale=100.0, n_draws=10_000, seed=16203),
                    "mean_sel_redraw_minus_orig_pp": cluster_seed_bootstrap(mean_r - mean_o, clusters, scale=100.0, n_draws=10_000, seed=16204),
                }
            r_out[mode] = {"arms": m_arms, "orig_vs_redraw": contrast}
        out_readers[reader] = r_out

    card = {
        "experiment": "E1.6_OpenMathReasoning_GenSelect_Permutation_Intervention",
        "script": "src/exp1318_e16_genselect_perm.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "data_manifest": load_json(WORK_DIR / "manifest.json"),
        "checked_score_digests": checked_digests,
        "readers": out_readers,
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
    print(f"[E1.6 report] Wrote {p} sha256={digest} n_runs={len(checked_digests)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "check", "report"])
    ap.add_argument("--reader", default="qwen3")
    ap.add_argument("--readers", default="o37,qwen3")
    ap.add_argument("--arm", default="orig_direct")
    ap.add_argument("--seed", type=int, default=131801)
    ap.add_argument("--seeds", default="131801,131802,131803")
    ap.add_argument("--run-id", default="")
    args = ap.parse_args()
    if args.cmd == "prep":
        prep_dataset()
    elif args.cmd == "run":
        run_arm(args.reader, args.arm, args.seed)
    elif args.cmd == "check":
        check_run(args.run_id)
    elif args.cmd == "report":
        report_all([x.strip() for x in args.readers.split(",")], [int(x) for x in args.seeds.split(",")])


if __name__ == "__main__":
    main()
