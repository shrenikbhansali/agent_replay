#!/usr/bin/env python3
"""E1.2 — Multi-Dataset Natural Tie Audit (Wave 1, Claim C4 / Plan C W1.2).

Audits real public post-training datasets with TieAudit and strict two-stage verification:
1. openbmb/UltraFeedback + HuggingFaceH4/ultrafeedback_binarized (train_sft, test_sft, train_prefs, test_prefs)
2. openai/prm800k (phase2_train, phase2_test)
3. nvidia/HelpSteer2 (train, validation, preference)
4. lmarena-ai/arena-human-preference-55k (train.csv)
5. deepmind/code_contests (Python 3 multi-solution ties: length & style spread)

Zero raw benchmark text is ever written to results/oral/e12_dataset_audit/.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq

from tiebench import BENCH_ORAL, RESULTS_ORAL, ROOT, git_head_sha, hx, load_json, save_json, sha256_file, utc_now
from tiebench.tie_audit import SelectionRecord, audit_records

AC1231 = ROOT / ".bench" / "ac1231"
OUT_DIR = RESULTS_ORAL / "e12_dataset_audit"


def _norm(s: str) -> str:
    return " ".join(s.strip().split())


def audit_ultrafeedback_h4() -> Dict[str, Any]:
    """Deep audit of raw UltraFeedback + H4 SFT & DPO (prefs) tie-breaking & alphabetical model ordering."""
    raw_files = ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]
    # Index raw instructions -> completions + source corpus
    by_instr: Dict[str, Any] = {}
    dup_instr = 0
    raw_total = 0
    raw_alpha = 0
    raw_fixed_order = 0
    # Canonical 17-model order observed in UltraFeedback (alphabetical except pythia-12b at slot 3)
    slot_sum: defaultdict[str, float] = defaultdict(float)
    slot_n: Counter[str] = Counter()

    for fn in raw_files:
        with gzip.open(AC1231 / f"{fn}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                comps = r["completions"]
                raw_total += 1
                ms = [c["model"] for c in comps]
                if ms == sorted(ms):
                    raw_alpha += 1
                # Check if strictly alphabetical ignoring pythia-12b at end
                ms_no_py = [m for m in ms if m != "pythia-12b"]
                if ms_no_py == sorted(ms_no_py) and ("pythia-12b" not in ms or ms[-1] == "pythia-12b"):
                    raw_fixed_order += 1
                for i, m in enumerate(ms):
                    slot_sum[m] += i
                    slot_n[m] += 1
                instr = r["instruction"]
                if instr in by_instr:
                    by_instr[instr] = None
                    dup_instr += 1
                else:
                    by_instr[instr] = (fn, comps)

    def _audit_h4_split(parquet_path: Path, split_name: str, is_prefs: bool) -> Dict[str, Any]:
        pf = pq.ParquetFile(parquet_path)
        cols = ["prompt", "messages", "score_chosen"]
        if is_prefs:
            cols = ["prompt", "chosen", "rejected", "score_chosen", "score_rejected"]
        recs: List[SelectionRecord] = []
        n_rows = 0
        n_ambig = 0
        n_alpha_aligned = 0
        n_ties = 0
        n_distinct_ties = 0

        # SFT / chosen tie stats
        first_win: Counter[str] = Counter()
        last_win: Counter[str] = Counter()
        unif_win: defaultdict[str, float] = defaultdict(float)
        ties_present: Counter[str] = Counter()
        fg_first, fg_last = [], []
        len_first, len_last = [], []
        alpaca_vs_wiz70 = [0, 0]
        early_vs_late_fg_le = 0  # ties where first-max has <= fine-grained score than last-max

        # DPO prefs-specific stats: equal-score (score_chosen == score_rejected) pairs!
        dpo_eq_score = 0
        dpo_eq_score_distinct = 0
        dpo_eq_chosen_earlier_slot = 0
        dpo_eq_chosen_later_slot = 0
        dpo_eq_fg_diff: List[float] = []
        dpo_eq_len_diff: List[float] = []
        dpo_eq_model_chosen: Counter[str] = Counter()
        dpo_eq_model_rejected: Counter[str] = Counter()
        dpo_eq_fg_le = 0  # chosen has <= fine-grained score than rejected on equal-overall-score pair!
        dpo_strict_score = 0
        dpo_reversed_score = 0
        dpo_unmatched_rejected = 0

        for batch in pf.iter_batches(1024, columns=cols):
            for row in batch.to_pylist():
                n_rows += 1
                entry = by_instr.get(row["prompt"])
                if entry is None:
                    n_ambig += 1
                    continue
                corpus, comps = entry
                scores = [float(c["overall_score"]) for c in comps]
                resps = [c["response"] for c in comps]
                models = [c["model"] for c in comps]
                fgs = [float(c.get("fine-grained_score", 0.0)) for c in comps]
                lens = [float(len(x)) for x in resps]

                if models == sorted(models):
                    n_alpha_aligned += 1

                mx = max(scores)
                top = [i for i, s in enumerate(scores) if s == mx]
                chosen_text = row["chosen"][1]["content"] if is_prefs else row["messages"][1]["content"]
                # Verify exact first-max match
                first_idx = scores.index(mx)
                assert resps[first_idx] == chosen_text, f"H4 mismatch in {split_name}"

                # Distinctness grouping
                norm_map: Dict[str, int] = {}
                tgroups = []
                for x in resps:
                    nx = _norm(x)
                    if nx not in norm_map:
                        norm_map[nx] = len(norm_map)
                    tgroups.append(norm_map[nx])

                recs.append(
                    SelectionRecord(
                        request_id=f"{split_name}_{n_rows}",
                        cluster=f"{corpus}_{n_rows // 25}",
                        n_candidates=len(comps),
                        passing_indices=top,
                        selected_idx=first_idx,
                        text_groups=tgroups,
                        lengths=lens,
                        sources=models,
                        numeric_features={"fine_grained_score": fgs},
                        context=corpus,
                    )
                )

                if len(top) >= 2:
                    n_ties += 1
                    if len({tgroups[i] for i in top}) >= 2:
                        n_distinct_ties += 1
                        i0, i1 = top[0], top[-1]
                        first_win[models[i0]] += 1
                        last_win[models[i1]] += 1
                        for i in top:
                            unif_win[models[i]] += 1.0 / len(top)
                        for m in {models[i] for i in top}:
                            ties_present[m] += 1
                        fg_first.append(fgs[i0])
                        fg_last.append(fgs[i1])
                        len_first.append(lens[i0])
                        len_last.append(lens[i1])
                        if fgs[i0] <= fgs[i1]:
                            early_vs_late_fg_le += 1
                        ms_top = [models[i] for i in top]
                        if "alpaca-7b" in ms_top and "wizardlm-70b" in ms_top:
                            alpaca_vs_wiz70[0 if ms_top[0] == "alpaca-7b" else 1] += 1

                if is_prefs:
                    sc_c, sc_r = float(row["score_chosen"]), float(row["score_rejected"])
                    if sc_c > sc_r:
                        dpo_strict_score += 1
                    elif sc_c < sc_r:
                        dpo_reversed_score += 1
                    else:
                        dpo_eq_score += 1
                        rej_text = row["rejected"][1]["content"]
                        # Find rejected index in comps (excluding first_idx if possible)
                        rej_idxs = [i for i, txt in enumerate(resps) if txt == rej_text and i != first_idx]
                        if not rej_idxs:
                            if rej_text == chosen_text:
                                continue
                            dpo_unmatched_rejected += 1
                            continue
                        ridx = rej_idxs[0]
                        if _norm(chosen_text) != _norm(rej_text):
                            dpo_eq_score_distinct += 1
                            if first_idx < ridx:
                                dpo_eq_chosen_earlier_slot += 1
                            else:
                                dpo_eq_chosen_later_slot += 1
                            dpo_eq_fg_diff.append(fgs[first_idx] - fgs[ridx])
                            dpo_eq_len_diff.append(lens[first_idx] - lens[ridx])
                            dpo_eq_model_chosen[models[first_idx]] += 1
                            dpo_eq_model_rejected[models[ridx]] += 1
                            if fgs[first_idx] <= fgs[ridx]:
                                dpo_eq_fg_le += 1

        ta = audit_records(recs, n_perm=1000, n_boot=1000, seed=20261225)
        model_table = {}
        for m in sorted(slot_n.keys(), key=lambda x: slot_sum[x] / slot_n[x]):
            f_cnt, l_cnt, u_cnt = first_win[m], last_win[m], unif_win[m]
            model_table[m] = {
                "mean_slot_raw": round(slot_sum[m] / slot_n[m], 4),
                "ties_present": int(ties_present[m]),
                "first_max_wins": int(f_cnt),
                "uniform_expected": round(float(u_cnt), 2),
                "last_max_wins": int(l_cnt),
                "first_minus_uniform": round(float(f_cnt - u_cnt), 2),
                "first_minus_last": int(f_cnt - l_cnt),
                "first_to_uniform_ratio": round(float(f_cnt / u_cnt), 4) if u_cnt > 0 else None,
            }

        res: Dict[str, Any] = {
            "split": split_name,
            "n_rows": n_rows,
            "n_ambiguous_skipped": n_ambig,
            "n_aligned": len(recs),
            "pct_strictly_alphabetical": round(100.0 * n_alpha_aligned / max(1, len(recs)), 3),
            "n_score_ties": n_ties,
            "n_distinct_ties": n_distinct_ties,
            "tau_distinct_pct": round(100.0 * n_distinct_ties / max(1, len(recs)), 3),
            "first_vs_last_on_distinct_ties": {
                "fg_score_first_mean": round(float(np.mean(fg_first)), 4) if fg_first else None,
                "fg_score_last_mean": round(float(np.mean(fg_last)), 4) if fg_last else None,
                "fg_score_diff": round(float(np.mean(fg_first) - np.mean(fg_last)), 4) if fg_first else None,
                "frac_first_fg_le_last": round(early_vs_late_fg_le / max(1, len(fg_first)), 4),
                "char_len_first_mean": round(float(np.mean(len_first)), 2) if len_first else None,
                "char_len_last_mean": round(float(np.mean(len_last)), 2) if len_last else None,
                "char_len_first_median": round(float(np.median(len_first)), 1) if len_first else None,
                "char_len_last_median": round(float(np.median(len_last)), 1) if len_last else None,
                "alpaca7b_vs_wizardlm70b_first_wins": alpaca_vs_wiz70,
            },
            "tie_audit": ta,
            "per_model_tie_shift": model_table,
        }
        if is_prefs:
            dpo_model_net = {}
            all_dpo_m = sorted(set(dpo_eq_model_chosen) | set(dpo_eq_model_rejected), key=lambda x: slot_sum[x] / slot_n[x])
            for m in all_dpo_m:
                c_m, r_m = dpo_eq_model_chosen[m], dpo_eq_model_rejected[m]
                dpo_model_net[m] = {"chosen": int(c_m), "rejected": int(r_m), "net": int(c_m - r_m)}
            res["dpo_equal_score_pairs"] = {
                "n_strict_score_gt": dpo_strict_score,
                "n_reversed_score_lt": dpo_reversed_score,
                "n_equal_score_total": dpo_eq_score,
                "n_equal_score_distinct": dpo_eq_score_distinct,
                "pct_equal_score_of_aligned": round(100.0 * dpo_eq_score / max(1, len(recs)), 3),
                "chosen_earlier_slot": dpo_eq_chosen_earlier_slot,
                "chosen_later_slot": dpo_eq_chosen_later_slot,
                "pct_chosen_earlier_slot": round(
                    100.0 * dpo_eq_chosen_earlier_slot / max(1, dpo_eq_score_distinct), 4
                ),
                "n_chosen_fg_le_rejected": dpo_eq_fg_le,
                "pct_chosen_fg_le_rejected": round(100.0 * dpo_eq_fg_le / max(1, dpo_eq_score_distinct), 3),
                "fg_diff_mean": round(float(np.mean(dpo_eq_fg_diff)), 4) if dpo_eq_fg_diff else None,
                "char_len_diff_mean": round(float(np.mean(dpo_eq_len_diff)), 2) if dpo_eq_len_diff else None,
                "unmatched_rejected": dpo_unmatched_rejected,
                "per_model_equal_score_net": dpo_model_net,
            }
        return res

    return {
        "raw_ultrafeedback": {
            "n_total": raw_total,
            "n_dup_instructions": dup_instr,
            "n_strictly_alphabetical": raw_alpha,
            "pct_strictly_alphabetical": round(100.0 * raw_alpha / raw_total, 3),
            "n_deterministic_order_incl_pythia_last": raw_fixed_order,
            "pct_deterministic_order": round(100.0 * raw_fixed_order / raw_total, 3),
        },
        "h4_train_sft": _audit_h4_split(AC1231 / "train_sft-00000-of-00001.parquet", "train_sft", is_prefs=False),
        "h4_test_sft": _audit_h4_split(AC1231 / "test_sft-00000-of-00001.parquet", "test_sft", is_prefs=False),
        "h4_train_prefs": _audit_h4_split(BENCH_ORAL / "h4" / "train_prefs.parquet", "train_prefs", is_prefs=True),
        "h4_test_prefs": _audit_h4_split(BENCH_ORAL / "h4" / "test_prefs.parquet", "test_prefs", is_prefs=True),
    }


def audit_prm800k() -> Dict[str, Any]:
    """Audit PRM800K Phase 1 (actual chosen_completion) & Phase 2 (all positive ties)."""
    out: Dict[str, Any] = {}
    for phase in ("phase1", "phase2"):
        for split in ("train", "test"):
            recs: List[SelectionRecord] = []
            n_steps_total = 0
            n_pos_steps = 0
            n_tie_steps = 0
            chosen_matches_first = 0
            depth_ties: Counter[int] = Counter()
            with gzip.open(AC1231 / f"{phase}_{split}.jsonl.gz", "rt", encoding="utf-8") as f:
                for q_idx, line in enumerate(f):
                    item = json.loads(line)
                    if item.get("is_initial_screening_question") or item.get("is_quality_control_question"):
                        continue
                    for j, step in enumerate(item["label"]["steps"]):
                        n_steps_total += 1
                        opts = step.get("completions") or []
                        if step.get("human_completion") is not None or len(opts) < 2:
                            continue
                        if any(x.get("flagged") for x in opts):
                            continue
                        ratings = [x.get("rating") for x in opts]
                        if not all(type(v) is int and v in (-1, 0, 1) for v in ratings):
                            continue
                        pos_idxs = [i for i, v in enumerate(ratings) if v == 1]
                        if not pos_idxs:
                            continue
                        texts = [x.get("text", "") for x in opts]
                        n_pos_steps += 1
                        # Phase 1 has explicit chosen_completion; Phase 2 has chosen_completion=None -> audit standard first-max
                        ch = step.get("chosen_completion")
                        if phase == "phase1":
                            if ch is None or ch not in pos_idxs:
                                continue
                            sel_idx = int(ch)
                        else:
                            sel_idx = pos_idxs[0]
                        if len(pos_idxs) >= 2:
                            n_tie_steps += 1
                            depth_ties[min(j, 10)] += 1
                            if sel_idx == pos_idxs[0]:
                                chosen_matches_first += 1
                        norm_map: Dict[str, int] = {}
                        tgroups = []
                        for t in texts:
                            nt = _norm(t)
                            if nt not in norm_map:
                                norm_map[nt] = len(norm_map)
                            tgroups.append(norm_map[nt])
                        recs.append(
                            SelectionRecord(
                                request_id=f"prm_{phase}_{split}_{q_idx}_{j}",
                                cluster=f"q_{q_idx}",
                                n_candidates=len(opts),
                                passing_indices=pos_idxs,
                                selected_idx=sel_idx,
                                text_groups=tgroups,
                                lengths=[float(len(t)) for t in texts],
                                context=f"depth_{min(j, 5)}",
                            )
                        )
            ta = audit_records(recs, n_perm=1000, n_boot=1000, seed=20261226)
            out[f"{phase}_{split}"] = {
                "selection_mode": "actual_chosen_completion" if phase == "phase1" else "first_max_on_positive_steps",
                "n_steps_total": n_steps_total,
                "n_eligible_positive_steps": n_pos_steps,
                "n_positive_tie_steps": n_tie_steps,
                "selected_is_first_pos_on_ties": chosen_matches_first,
                "tie_audit": ta,
                "ties_by_depth_capped10": {str(k): int(v) for k, v in sorted(depth_ties.items())},
            }
    return out


def audit_helpsteer2() -> Dict[str, Any]:
    """Audit HelpSteer2 train/val score ties (first-max vs uniform) and preference human ties."""
    attrs = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]
    out: Dict[str, Any] = {}
    for split in ("train", "validation"):
        by_prompt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        with gzip.open(BENCH_ORAL / "helpsteer2" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                by_prompt[r["prompt"]].append(r)
        pair_groups = [v for v in by_prompt.values() if len(v) >= 2]
        attr_ties: Dict[str, Any] = {}
        for attr in attrs + ["mean_composite"]:
            n_ties = 0
            n_distinct = 0
            recs: List[SelectionRecord] = []
            for gi, grp in enumerate(pair_groups):
                if attr == "mean_composite":
                    scores = [sum(float(x[a]) for a in attrs) / len(attrs) for x in grp]
                else:
                    scores = [float(x[attr]) for x in grp]
                mx = max(scores)
                top = [i for i, s in enumerate(scores) if s == mx]
                texts = [x["response"] for x in grp]
                norm_map: Dict[str, int] = {}
                tgroups = []
                for t in texts:
                    nt = _norm(t)
                    if nt not in norm_map:
                        norm_map[nt] = len(norm_map)
                    tgroups.append(norm_map[nt])
                if len(top) >= 2:
                    n_ties += 1
                    if len({tgroups[i] for i in top}) >= 2:
                        n_distinct += 1
                # Audit what happens under standard first-max binarization (`max(zip(scores, resps), key=lambda x: x[0])`)
                recs.append(
                    SelectionRecord(
                        request_id=f"hs2_{split}_{attr}_{gi}",
                        cluster=f"g_{gi // 10}",
                        n_candidates=len(grp),
                        passing_indices=top,
                        selected_idx=top[0],
                        text_groups=tgroups,
                        lengths=[float(len(t)) for t in texts],
                    )
                )
            ta = audit_records(recs, n_perm=500, n_boot=500, seed=20261227)
            attr_ties[attr] = {
                "n_prompt_groups": len(pair_groups),
                "n_ties": n_ties,
                "n_distinct_ties": n_distinct,
                "tau_distinct_pct": round(100.0 * n_distinct / max(1, len(pair_groups)), 3),
                "first_max_kappa_pos": round(float(ta["position"]["kappa"]), 4),
                "first_max_kappa_len": round(float(ta["length"]["kappa"]), 4),
                "first_max_len_p_perm": round(float(ta["length"]["p_perm"]), 4),
            }
        out[split] = attr_ties

    # Preference subset (human preference_strength in {-3..-1, 0, +1..+3})
    pref_strengths: Counter[int] = Counter()
    pref_n = 0
    pref_len_win_longer = 0
    pref_decisive = 0
    with gzip.open(BENCH_ORAL / "helpsteer2" / "preference.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pref_n += 1
            st = int(r["preference_strength"])
            pref_strengths[st] += 1
            if st != 0:
                pref_decisive += 1
                l1, l2 = len(r["response_1"]), len(r["response_2"])
                # st < 0 => response_1 better; st > 0 => response_2 better
                if (st < 0 and l1 > l2) or (st > 0 and l2 > l1):
                    pref_len_win_longer += 1
    out["preference_human"] = {
        "n_total": pref_n,
        "strength_counts": {str(k): int(v) for k, v in sorted(pref_strengths.items())},
        "n_exact_ties_strength_0": int(pref_strengths[0]),
        "pct_exact_ties": round(100.0 * pref_strengths[0] / max(1, pref_n), 3),
        "n_resp1_preferred": sum(v for k, v in pref_strengths.items() if k < 0),
        "n_resp2_preferred": sum(v for k, v in pref_strengths.items() if k > 0),
        "pct_decisive_prefers_longer": round(100.0 * pref_len_win_longer / max(1, pref_decisive), 3),
    }
    return out


def audit_arena55k() -> Dict[str, Any]:
    """Audit Chatbot Arena 55k human ties, position symmetry, and length preference."""
    csv.field_size_limit(1 << 24)
    n_total = 0
    n_a, n_b, n_tie = 0, 0, 0
    longer_wins = 0
    decisive_diff_len = 0
    model_slot: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    with (BENCH_ORAL / "pref" / "arena.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            n_total += 1
            wa, wb, wt = int(row["winner_model_a"]), int(row["winner_model_b"]), int(row["winner_tie"])
            n_a += wa
            n_b += wb
            n_tie += wt
            model_slot[row["model_a"]][0] += 1
            model_slot[row["model_b"]][1] += 1
            if wt == 0:
                la, lb = len(row["response_a"]), len(row["response_b"])
                if la != lb:
                    decisive_diff_len += 1
                    if (wa == 1 and la > lb) or (wb == 1 and lb > la):
                        longer_wins += 1
    # Check max model slot imbalance
    slot_fracs = [c[0] / (c[0] + c[1]) for c in model_slot.values() if (c[0] + c[1]) >= 50]
    return {
        "n_total": n_total,
        "n_winner_a": n_a,
        "n_winner_b": n_b,
        "n_human_tie": n_tie,
        "pct_human_tie": round(100.0 * n_tie / max(1, n_total), 3),
        "pct_a_among_decisive": round(100.0 * n_a / max(1, n_a + n_b), 3),
        "pct_longer_wins_decisive": round(100.0 * longer_wins / max(1, decisive_diff_len), 3),
        "n_models_ge50": len(slot_fracs),
        "model_slot_a_rate_range": [round(min(slot_fracs), 4), round(max(slot_fracs), 4)] if slot_fracs else None,
    }


def audit_code_contests() -> Dict[str, Any]:
    """Audit natural multi-solution ties in cached DeepMind CodeContests (Python 3 passing code)."""
    from datasets import load_dataset

    out: Dict[str, Any] = {}
    for split in ("valid", "test"):
        ds = load_dataset("deepmind/code_contests", split=split)
        n_probs = len(ds)
        n_with_py3 = 0
        n_with_2plus_distinct_py3 = 0
        py3_counts = []
        len_ratios = []
        shortest_lens, longest_lens = [], []
        # Check defensive/style divergence: try/except or edge checks or helper funcs between shortest & longest passing
        short_has_def, long_has_def = 0, 0
        short_has_comments, long_has_comments = 0, 0
        for row in ds:
            sols = row["solutions"]
            langs = sols["language"]
            codes = sols["solution"]
            # language == 3 is Python 3 in CodeContests
            py3 = list(dict.fromkeys([c.strip() for l, c in zip(langs, codes) if l == 3 and c.strip()]))
            if py3:
                n_with_py3 += 1
                py3_counts.append(len(py3))
            if len(py3) >= 2:
                n_with_2plus_distinct_py3 += 1
                by_len = sorted(py3, key=len)
                sh, lg = by_len[0], by_len[-1]
                shortest_lens.append(len(sh))
                longest_lens.append(len(lg))
                len_ratios.append(len(lg) / max(1, len(sh)))
                short_has_def += int("def " in sh)
                long_has_def += int("def " in lg)
                short_has_comments += int("#" in sh)
                long_has_comments += int("#" in lg)
        out[split] = {
            "n_problems": n_probs,
            "n_with_py3": n_with_py3,
            "n_with_ge2_distinct_py3_ties": n_with_2plus_distinct_py3,
            "tau_among_py3_pct": round(100.0 * n_with_2plus_distinct_py3 / max(1, n_with_py3), 3),
            "median_distinct_py3_per_problem": float(np.median(py3_counts)) if py3_counts else 0.0,
            "mean_distinct_py3_per_problem": round(float(np.mean(py3_counts)), 2) if py3_counts else 0.0,
            "shortest_passing_median_chars": float(np.median(shortest_lens)) if shortest_lens else 0.0,
            "longest_passing_median_chars": float(np.median(longest_lens)) if longest_lens else 0.0,
            "median_longest_to_shortest_ratio": round(float(np.median(len_ratios)), 2) if len_ratios else 0.0,
            "pct_uses_functions_shortest_vs_longest": [
                round(100.0 * short_has_def / max(1, n_with_2plus_distinct_py3), 2),
                round(100.0 * long_has_def / max(1, n_with_2plus_distinct_py3), 2),
            ],
            "pct_has_comments_shortest_vs_longest": [
                round(100.0 * short_has_comments / max(1, n_with_2plus_distinct_py3), 2),
                round(100.0 * long_has_comments / max(1, n_with_2plus_distinct_py3), 2),
            ],
        }
    return out


def independent_verify(summary_path: Path) -> Dict[str, Any]:
    """Stage-2 independent CPU verification of E1.2 core integer invariants."""
    card = load_json(summary_path)
    # Independently recount UltraFeedback raw alphabetical rate & H4 train_prefs equal-score count
    raw_total = 0
    raw_alpha = 0
    for fn in ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]:
        with gzip.open(AC1231 / f"{fn}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                raw_total += 1
                ms = [c["model"] for c in r["completions"]]
                if ms == sorted(ms):
                    raw_alpha += 1
    assert raw_total == card["ultrafeedback_h4"]["raw_ultrafeedback"]["n_total"]
    assert raw_alpha == card["ultrafeedback_h4"]["raw_ultrafeedback"]["n_strictly_alphabetical"]

    # Independently recount H4 train_prefs score_chosen == score_rejected directly from parquet
    pf = pq.ParquetFile(BENCH_ORAL / "h4" / "train_prefs.parquet")
    eq_cnt = 0
    row_cnt = 0
    for batch in pf.iter_batches(2048, columns=["score_chosen", "score_rejected"]):
        d = batch.to_pydict()
        for a, b in zip(d["score_chosen"], d["score_rejected"]):
            row_cnt += 1
            if float(a) == float(b):
                eq_cnt += 1
    assert row_cnt == card["ultrafeedback_h4"]["h4_train_prefs"]["n_rows"]
    # Note: card's n_equal_score_total excludes ambiguous instructions (22 rows)
    assert card["ultrafeedback_h4"]["h4_train_prefs"]["dpo_equal_score_pairs"]["n_equal_score_total"] <= eq_cnt
    assert (
        eq_cnt - card["ultrafeedback_h4"]["h4_train_prefs"]["dpo_equal_score_pairs"]["n_equal_score_total"]
        <= card["ultrafeedback_h4"]["h4_train_prefs"]["n_ambiguous_skipped"]
    )
    # Verify Arena 55k counts independently
    csv.field_size_limit(1 << 24)
    na, nb, nt = 0, 0, 0
    with (BENCH_ORAL / "pref" / "arena.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            na += int(row["winner_model_a"])
            nb += int(row["winner_model_b"])
            nt += int(row["winner_tie"])
    assert (na, nb, nt) == (
        card["arena55k"]["n_winner_a"],
        card["arena55k"]["n_winner_b"],
        card["arena55k"]["n_human_tie"],
    )
    return {
        "verified": True,
        "summary_sha256": sha256_file(summary_path),
        "raw_total_recount": raw_total,
        "raw_alpha_recount": raw_alpha,
        "h4_train_prefs_raw_eq_score": eq_cnt,
        "arena55k_recount": [na, nb, nt],
        "timestamp_utc": utc_now(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "check"])
    args = ap.parse_args()
    summary_path = OUT_DIR / "summary.json"
    check_path = OUT_DIR / "checked.json"

    if args.mode == "run":
        print("[E1.2] Auditing UltraFeedback + H4 SFT/Prefs...", flush=True)
        uf = audit_ultrafeedback_h4()
        print("[E1.2] Auditing PRM800K...", flush=True)
        prm = audit_prm800k()
        print("[E1.2] Auditing HelpSteer2...", flush=True)
        hs2 = audit_helpsteer2()
        print("[E1.2] Auditing Arena 55k...", flush=True)
        arena = audit_arena55k()
        print("[E1.2] Auditing CodeContests...", flush=True)
        cc = audit_code_contests()

        card = {
            "experiment": "E1.2_multi_dataset_natural_tie_audit",
            "script": "src/exp1302_dataset_audit.py",
            "script_sha256": sha256_file(Path(__file__)),
            "git_head": git_head_sha(),
            "timestamp_utc": utc_now(),
            "ultrafeedback_h4": uf,
            "prm800k": prm,
            "helpsteer2": hs2,
            "arena55k": arena,
            "code_contests": cc,
        }
        digest = save_json(summary_path, card, privacy_check=True, overwrite=True)
        print(f"[E1.2] Wrote privacy-checked summary.json sha256={digest}", flush=True)
    else:
        chk = independent_verify(summary_path)
        digest = save_json(check_path, chk, privacy_check=True, overwrite=True)
        print(f"[E1.2] Independent verification PASSED checked.json sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
