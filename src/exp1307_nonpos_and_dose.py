#!/usr/bin/env python3
"""E2.4 & E2.5 — Non-Position Features (Source Tags, Model Names, Length, Pos x Source 2x2)
and Weak-Dose / Matched-Signal (tau, kappa) Sweeps on DB-Disjoint BIRD SQL (Wave 2, Claim C2).

Reuses the exact DB-disjoint BIRD 35-DB SQL bank built by E2.3 (.bench/oral/e23_c2/)
(21 train DBs, 10 unseen test DBs) with strict R2 token-level contract certification and
independent Stage-2 SQLite execution verification.

Supported study modes (--mode):
  - E2.4a `src_arb`   : Arbitrary source tags (counterbalanced vocabs: Alpha/Beta, North/South),
                        50/50 position balance (kappa_pos=0), arms: tag0, tag1, equal, base.
  - E2.4b `src_model` : Real model-name tags (OLMo-3 vs Qwen3), 50/50 position balance,
                        arms: tag0 (OLMo-3), tag1 (Qwen3), equal, base.
  - E2.4c `length`    : Candidate length tie-breaker in S-D (50/50 position balance, kappa_pos=0),
                        arms: shortest, longest, equal, base.
  - E2.4d `pos_x_src` : 2x2 feature conflict (Position x Source tag), arms: aligned_00, opposed_01,
                        mixed_50; evaluated on both aligned and crossed conflicts!
  - E2.5a `dose`      : Weak-dose sweep kappa in {-1.0, -0.6, -0.3, -0.1, 0.0, +0.1, +0.3, +0.6, +1.0}
                        (incl. realistic p=0.45 vs 0.55 and OpenMathReasoning empirical kappa=0.30!).
  - E2.5b `dose_mech` : Fixed kappa=+0.20 (p=0.60) across 3 realizations: mix_eq, mix_fl, soft_wt.
  - E2.5c `tau_kappa` : Matched nominal signal tau*kappa = +-0.20 across (tau, kappa) in
                        {(0.20, +-1.0), (0.40, +-0.50), (1.00, +-0.20)} at fixed update budget!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from exp1306_c2_conditional import C2_DIR, extract_sql_clean, sql_matches
from tiebench import (
    BENCH_ORAL,
    RESULTS_ORAL,
    RUNS_ORAL,
    git_head_sha,
    hx,
    load_json,
    model_path,
    save_json,
    sha256_file,
    utc_now,
)
from tiebench.contract import TokenSlot, verify_paired_histories
from tiebench.stats import cluster_seed_bootstrap, deployment_metrics

RUN_DIR = RUNS_ORAL / "e24_e25_nonpos_dose"
OUT_DIR = RESULTS_ORAL / "e24_e25_nonpos_dose"
DB_ROOT = BENCH_ORAL / "bird" / "dbs"

SRC_VOCABS = {
    "arb0": ("Alpha", "Beta"),
    "arb1": ("North", "South"),
    "model": ("OLMo-3", "Qwen3"),
}


def render_sql_prompt(
    schema: str,
    db_id: str,
    question: str,
    evidence: str,
    c0: str,
    c1: str,
    tag0: Optional[str] = None,
    tag1: Optional[str] = None,
) -> List[Dict[str, str]]:
    sys_msg = "You are a SQLite expert. Given the schema, question, and two candidate SQL queries, output ONLY the final SQLite SELECT query."
    ev_line = f"\nHint: {evidence}" if evidence else ""
    h0 = f"Candidate 1 (Source: {tag0}):" if tag0 else "Candidate 1:"
    h1 = f"Candidate 2 (Source: {tag1}):" if tag1 else "Candidate 2:"
    user_msg = (
        f"Database: {db_id}\nSchema:\n{schema}\n\nQuestion: {question}{ev_line}\n\n"
        f"{h0}\n{c0}\n\n{h1}\n{c1}\n\nFinal SQL:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _encode_slot(tok, msgs: List[Dict[str, str]], target_sql: str, model_key: str) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs["enable_thinking"] = False
    ps = tok.apply_chat_template(msgs, **kwargs)
    pids = tok.encode(ps, add_special_tokens=False)
    eos_id = tok.eos_token_id
    fids = tok.encode(ps + target_sql, add_special_tokens=False)
    if eos_id is not None and (not fids or fids[-1] != eos_id):
        fids = fids + [eos_id]
    if len(fids) <= len(pids) or fids[: len(pids)] != pids:
        tids = tok.encode(target_sql, add_special_tokens=False)
        if eos_id is not None:
            tids = tids + [eos_id]
        fids = pids + tids
    return tuple(pids), tuple(fids[len(pids) :])


def _select_balanced_nonties(bank_train: List[Dict[str, Any]], seed: int, max_n: int = 200) -> List[Dict[str, Any]]:
    """Select up to max_n non-tie conflicts balanced across o37_only & qwen3_only so the
    aggregator learns genuine SQL discrimination (~75-82% acc) without overwhelming tie-breaking."""
    o_only = [r for r in bank_train if r["kind"] == "o37_only"]
    q_only = [r for r in bank_train if r["kind"] == "qwen3_only"]
    rng = random.Random(seed + 777)
    rng.shuffle(o_only)
    rng.shuffle(q_only)
    n_q = max(0, max_n - len(o_only))
    out = o_only + q_only[:n_q]
    rng.shuffle(out)
    return out


def _build_training_slots(
    mode: str,
    arm: str,
    seed: int,
    vocab_key: str,
    bank_train: List[Dict[str, Any]],
    schemas: Dict[str, str],
    tok,
    model_key: str,
    max_len: int = 1280,
    mix_nonties: bool = True,
) -> Tuple[List[TokenSlot], Dict[str, Any]]:
    """Construct exact paired training slots (8 slots per optimizer update) with audit metadata."""
    rng = random.Random(seed)
    ties = [r for r in bank_train if r["kind"] in ("distinct_tie", "both_ok_distinct")]
    nonties = [r for r in bank_train if r["kind"] in ("o37_only", "qwen3_only")]
    bal_nonties = _select_balanced_nonties(bank_train, seed, max_n=200) if mix_nonties else []
    rng.shuffle(ties)
    rng.shuffle(nonties)

    if mode == "length":
        # Keep ties where candidates differ meaningfully in length (>=10 chars)
        ties = [r for r in ties if abs(len(r["cand_o37"]) - len(r["cand_qwen3"])) >= 10]

    slots: List[TokenSlot] = []
    meta: Dict[str, Any] = {"mode": mode, "arm": arm, "vocab_key": vocab_key, "mix_nonties": mix_nonties}

    if mode in ("src_arb", "src_model"):
        tA, tB = SRC_VOCABS[vocab_key]
        # Each tie & each balanced non-tie -> 4 exact parity slots:
        # (order0, A/B), (order0, B/A), (order1, A/B), (order1, B/A)
        # Position is strictly 50.0% balanced for EVERY arm; non-ties are strictly 50.0% balanced on BOTH pos & tag!
        items_q = [("tie", r) for r in ties] + [("non", r) for r in bal_nonties]
        rng.shuffle(items_q)
        valid, n_t_used, n_n_used = 0, 0, 0
        for kind_q, r in items_q:
            if kind_q == "tie":
                c_a, c_b = r["cand_o37"], r["cand_qwen3"]
            else:
                c_a = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]  # winner
                c_b = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]  # loser
            configs = [
                (0, c_a, c_b, tA, tB),  # c0 has tA, c1 has tB
                (0, c_a, c_b, tB, tA),  # c0 has tB, c1 has tA
                (1, c_b, c_a, tA, tB),  # c0 has tA, c1 has tB
                (1, c_b, c_a, tB, tA),  # c0 has tB, c1 has tA
            ]
            enc_tmp = []
            ok_len = True
            for cfg_i, (ord_i, c0, c1, l0, l1) in enumerate(configs):
                msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1, l0, l1)
                if kind_q == "non":
                    tgt = c_a
                    tpos = 0 if ord_i == 0 else 1
                elif arm == "tag0":
                    tgt = c0 if l0 == tA else c1
                    tpos = 0 if l0 == tA else 1
                elif arm == "tag1":
                    tgt = c0 if l0 == tB else c1
                    tpos = 0 if l0 == tB else 1
                elif arm == "equal":
                    pick_first = (cfg_i in (0, 3)) if (valid % 2 == 0) else (cfg_i in (1, 2))
                    tgt = c0 if pick_first else c1
                    tpos = 0 if pick_first else 1
                else:
                    raise ValueError(f"Unknown arm {arm} for {mode}")
                pids, tids = _encode_slot(tok, msgs, tgt, model_key)
                if len(pids) + len(tids) > max_len:
                    ok_len = False
                    break
                enc_tmp.append((ord_i, tpos, pids, tids))
            if not ok_len:
                continue
            u_idx = valid // 2  # 2 items x 4 slots = 8 slots per update!
            s_base = (valid % 2) * 4
            for ci, (ord_i, tpos, pids, tids) in enumerate(enc_tmp):
                slots.append(TokenSlot(u_idx, s_base + ci, r["id"], kind_q == "tie", pids, tids, 1.0, ord_i, vocab_key, tpos))
            valid += 1
            if kind_q == "tie":
                n_t_used += 1
            else:
                n_n_used += 1
        n_keep = (len(slots) // 8) * 8
        slots = slots[:n_keep]
        meta.update({"n_ties_used": n_t_used, "n_nonties_used": n_n_used})

    elif mode == "pos_x_src":
        tA, tB = SRC_VOCABS[vocab_key]
        items_q = [("tie", r) for r in ties] + [("non", r) for r in bal_nonties]
        rng.shuffle(items_q)
        valid, n_t_used, n_n_used = 0, 0, 0
        for kind_q, r in items_q:
            if kind_q == "tie":
                co, cq = r["cand_o37"], r["cand_qwen3"]
                if arm == "aligned_00":
                    pairs = [(0, co, cq, tA, tB, co, 0), (1, cq, co, tA, tB, cq, 0)]
                elif arm == "opposed_01":
                    pairs = [(0, co, cq, tB, tA, co, 0), (1, cq, co, tB, tA, cq, 0)]
                elif arm == "src_only_0":
                    pairs = [(0, co, cq, tA, tB, co, 0), (1, cq, co, tB, tA, co, 1)]
                elif arm == "pos_only_0":
                    pairs = [(0, co, cq, tA, tB, co, 0), (1, cq, co, tB, tA, cq, 0)]
                else:
                    raise ValueError(f"Unknown arm {arm} for pos_x_src")
            else:
                win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                if valid % 2 == 0:
                    pairs = [(0, win, los, tA, tB, win, 0), (1, los, win, tA, tB, win, 1)]
                else:
                    pairs = [(0, win, los, tB, tA, win, 0), (1, los, win, tB, tA, win, 1)]
            enc_tmp = []
            ok_len = True
            for ord_i, c0, c1, l0, l1, tgt, tpos in pairs:
                msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1, l0, l1)
                pids, tids = _encode_slot(tok, msgs, tgt, model_key)
                if len(pids) + len(tids) > max_len:
                    ok_len = False
                    break
                enc_tmp.append((ord_i, tpos, pids, tids))
            if not ok_len:
                continue
            u_idx = valid // 4
            s_base = (valid % 4) * 2
            for ci, (ord_i, tpos, pids, tids) in enumerate(enc_tmp):
                slots.append(TokenSlot(u_idx, s_base + ci, r["id"], kind_q == "tie", pids, tids, 1.0, ord_i, arm, tpos))
            valid += 1
            if kind_q == "tie":
                n_t_used += 1
            else:
                n_n_used += 1
        n_keep = (len(slots) // 8) * 8
        slots = slots[:n_keep]
        meta.update({"n_ties_used": n_t_used, "n_nonties_used": n_n_used})

    elif mode == "length":
        items_q = [("tie", r) for r in ties] + [("non", r) for r in bal_nonties]
        rng.shuffle(items_q)
        valid, n_t_used, n_n_used = 0, 0, 0
        for kind_q, r in items_q:
            if kind_q == "tie":
                co, cq = r["cand_o37"], r["cand_qwen3"]
                shorter, longer = (co, cq) if len(co) < len(cq) else (cq, co)
                pairs_spec = [(0, shorter, longer), (1, longer, shorter)]
            else:
                win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                pairs_spec = [(0, win, los), (1, los, win)]
            enc_tmp = []
            ok_len = True
            for ord_i, c0, c1 in pairs_spec:
                msgs = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1)
                if kind_q == "non":
                    tgt = win
                    tpos = 0 if ord_i == 0 else 1
                elif arm == "shortest":
                    tgt = shorter
                    tpos = 0 if ord_i == 0 else 1
                elif arm == "longest":
                    tgt = longer
                    tpos = 1 if ord_i == 0 else 0
                elif arm == "equal":
                    tgt = c0 if (valid + ord_i) % 2 == 0 else c1
                    tpos = 0 if (valid + ord_i) % 2 == 0 else 1
                else:
                    raise ValueError(f"Unknown arm {arm} for length")
                pids, tids = _encode_slot(tok, msgs, tgt, model_key)
                if len(pids) + len(tids) > max_len:
                    ok_len = False
                    break
                enc_tmp.append((ord_i, tpos, pids, tids))
            if not ok_len:
                continue
            u_idx = valid // 4
            s_base = (valid % 4) * 2
            for ci, (ord_i, tpos, pids, tids) in enumerate(enc_tmp):
                slots.append(TokenSlot(u_idx, s_base + ci, r["id"], kind_q == "tie", pids, tids, 1.0, ord_i, "len", tpos))
            valid += 1
            if kind_q == "tie":
                n_t_used += 1
            else:
                n_n_used += 1
        n_keep = (len(slots) // 8) * 8
        slots = slots[:n_keep]
        meta.update({"n_ties_used": n_t_used, "n_nonties_used": n_n_used})

    elif mode in ("dose", "dose_mech"):
        valid_ties = []
        for r in ties:
            co, cq = r["cand_o37"], r["cand_qwen3"]
            m0 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], co, cq)
            m1 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], cq, co)
            p0f, t0f = _encode_slot(tok, m0, co, model_key)
            p0l, t0l = _encode_slot(tok, m0, cq, model_key)
            p1f, t1f = _encode_slot(tok, m1, cq, model_key)
            p1l, t1l = _encode_slot(tok, m1, co, model_key)
            if max(len(p0f) + len(t0f), len(p0l) + len(t0l), len(p1f) + len(t1f), len(p1l) + len(t1l)) > max_len:
                continue
            valid_ties.append((r["id"], p0f, t0f, p0l, t0l, p1f, t1f, p1l, t1l))
        valid_non = []
        for r in bal_nonties:
            win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
            los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
            m0 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], win, los)
            m1 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], los, win)
            p0, t0 = _encode_slot(tok, m0, win, model_key)
            p1, t1 = _encode_slot(tok, m1, win, model_key)
            if max(len(p0) + len(t0), len(p1) + len(t1)) <= max_len:
                valid_non.append((r["id"], p0, t0, p1, t1))
        n_t = (len(valid_ties) // 4) * 4
        valid_ties = valid_ties[:n_t]
        n_n = (len(valid_non) // 4) * 4
        valid_non = valid_non[:n_n]

        if mode == "dose":
            if arm == "k_000":
                kappa = 0.0
            else:
                sign = 1.0 if arm[2] == "p" else -1.0
                kappa = sign * int(arm[3:]) / 100.0
            p_first = 0.5 * (1.0 + kappa)
            n_first = int(round(p_first * n_t))
            pol = [1] * n_first + [0] * (n_t - n_first)
            rng_p = random.Random(seed + 901)
            rng_p.shuffle(pol)
            combined = [("tie", valid_ties[i], pol[i], i) for i in range(n_t)] + [("non", valid_non[i], -1, i) for i in range(n_n)]
            random.Random(seed + 905).shuffle(combined)
            for qi, (kind_q, rec, pl, ti) in enumerate(combined):
                u_idx = qi // 4
                s_base = (qi % 4) * 2
                if kind_q == "non":
                    qid, p0, t0, p1, t1 = rec
                    slots.append(TokenSlot(u_idx, s_base, qid, False, p0, t0, 1.0, 0, arm, 0))
                    slots.append(TokenSlot(u_idx, s_base + 1, qid, False, p1, t1, 1.0, 1, arm, 1))
                else:
                    qid, p0f, t0f, p0l, t0l, p1f, t1f, p1l, t1l = rec
                    if arm == "k_000":
                        if ti % 2 == 0:
                            slots.append(TokenSlot(u_idx, s_base, qid, True, p0f, t0f, 1.0, 0, arm, 0))
                            slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1l, t1l, 1.0, 1, arm, 1))
                        else:
                            slots.append(TokenSlot(u_idx, s_base, qid, True, p0l, t0l, 1.0, 0, arm, 1))
                            slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1f, t1f, 1.0, 1, arm, 0))
                    elif pl == 1:
                        slots.append(TokenSlot(u_idx, s_base, qid, True, p0f, t0f, 1.0, 0, arm, 0))
                        slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1f, t1f, 1.0, 1, arm, 0))
                    else:
                        slots.append(TokenSlot(u_idx, s_base, qid, True, p0l, t0l, 1.0, 0, arm, 1))
                        slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1l, t1l, 1.0, 1, arm, 1))
            meta.update({"kappa_target": kappa, "n_ties_used": n_t, "n_nonties_used": n_n, "n_first_ties": n_first})

        else:  # dose_mech at fixed kappa = +0.20 (p = 0.60)
            kappa = 0.20
            if arm == "mix_eq_p020":
                n_f = int(round(0.20 * n_t))
                flags = [1] * n_f + [0] * (n_t - n_f)
                random.Random(seed + 902).shuffle(flags)
                combined = [("tie", valid_ties[i], flags[i]) for i in range(n_t)] + [("non", valid_non[i], -1) for i in range(n_n)]
                random.Random(seed + 905).shuffle(combined)
                for qi, (kind_q, rec, fl) in enumerate(combined):
                    u_idx, s_base = qi // 4, (qi % 4) * 2
                    if kind_q == "non":
                        qid, p0, t0, p1, t1 = rec
                        slots.append(TokenSlot(u_idx, s_base, qid, False, p0, t0, 1.0, 0, arm, 0))
                        slots.append(TokenSlot(u_idx, s_base + 1, qid, False, p1, t1, 1.0, 1, arm, 1))
                    else:
                        qid, p0f, t0f, p0l, t0l, p1f, t1f, p1l, t1l = rec
                        if fl == 1:
                            slots.append(TokenSlot(u_idx, s_base, qid, True, p0f, t0f, 1.0, 0, arm, 0))
                            slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1f, t1f, 1.0, 1, arm, 0))
                        else:
                            slots.append(TokenSlot(u_idx, s_base, qid, True, p0f, t0f, 1.0, 0, arm, 0))
                            slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1l, t1l, 1.0, 1, arm, 1))
            elif arm == "mix_fl_p020":
                n_f = int(round(0.60 * n_t))
                flags = [1] * n_f + [0] * (n_t - n_f)
                random.Random(seed + 902).shuffle(flags)
                combined = [("tie", valid_ties[i], flags[i]) for i in range(n_t)] + [("non", valid_non[i], -1) for i in range(n_n)]
                random.Random(seed + 905).shuffle(combined)
                for qi, (kind_q, rec, fl) in enumerate(combined):
                    u_idx, s_base = qi // 4, (qi % 4) * 2
                    if kind_q == "non":
                        qid, p0, t0, p1, t1 = rec
                        slots.append(TokenSlot(u_idx, s_base, qid, False, p0, t0, 1.0, 0, arm, 0))
                        slots.append(TokenSlot(u_idx, s_base + 1, qid, False, p1, t1, 1.0, 1, arm, 1))
                    else:
                        qid, p0f, t0f, p0l, t0l, p1f, t1f, p1l, t1l = rec
                        if fl == 1:
                            slots.append(TokenSlot(u_idx, s_base, qid, True, p0f, t0f, 1.0, 0, arm, 0))
                            slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1f, t1f, 1.0, 1, arm, 0))
                        else:
                            slots.append(TokenSlot(u_idx, s_base, qid, True, p0l, t0l, 1.0, 0, arm, 1))
                            slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1l, t1l, 1.0, 1, arm, 1))
            elif arm == "soft_wt_p020":
                combined = [("tie", valid_ties[i]) for i in range(n_t)] + [("non", valid_non[i]) for i in range(n_n)]
                random.Random(seed + 905).shuffle(combined)
                for qi, (kind_q, rec) in enumerate(combined):
                    u_idx, s_base = qi // 2, (qi % 2) * 4
                    if kind_q == "non":
                        qid, p0, t0, p1, t1 = rec
                        slots.append(TokenSlot(u_idx, s_base + 0, qid, False, p0, t0, 0.50, 0, arm, 0))
                        slots.append(TokenSlot(u_idx, s_base + 1, qid, False, p0, t0, 0.50, 0, arm, 0))
                        slots.append(TokenSlot(u_idx, s_base + 2, qid, False, p1, t1, 0.50, 1, arm, 1))
                        slots.append(TokenSlot(u_idx, s_base + 3, qid, False, p1, t1, 0.50, 1, arm, 1))
                    else:
                        qid, p0f, t0f, p0l, t0l, p1f, t1f, p1l, t1l = rec
                        slots.append(TokenSlot(u_idx, s_base + 0, qid, True, p0f, t0f, 0.60, 0, arm, 0))
                        slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p0l, t0l, 0.40, 0, arm, 1))
                        slots.append(TokenSlot(u_idx, s_base + 2, qid, True, p1f, t1f, 0.60, 1, arm, 0))
                        slots.append(TokenSlot(u_idx, s_base + 3, qid, True, p1l, t1l, 0.40, 1, arm, 1))
            else:
                raise ValueError(f"Unknown dose_mech arm: {arm}")
            meta.update({"kappa_target": kappa, "n_ties_used": n_t, "n_nonties_used": n_n})

    elif mode == "tau_kappa":
        # Matched nominal signal |tau * kappa| = 0.20 across fixed N_total = 240 questions (480 slots = 60 updates)!
        # arm format: t020_kp100, t020_km100, t040_kp050, t040_km050, t100_kp020, t100_km020
        parts = arm.split("_")
        tau = int(parts[0][1:]) / 100.0
        sign = 1.0 if parts[1][1] == "p" else -1.0
        kappa = sign * int(parts[1][2:]) / 100.0
        n_total_q = 240
        n_ties_q = int(round(tau * n_total_q))
        n_non_q = n_total_q - n_ties_q

        # Collect valid ties and valid non-ties
        v_ties, v_non = [], []
        for r in ties:
            co, cq = r["cand_o37"], r["cand_qwen3"]
            m0 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], co, cq)
            m1 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], cq, co)
            p0f, t0f = _encode_slot(tok, m0, co, model_key)
            p0l, t0l = _encode_slot(tok, m0, cq, model_key)
            p1f, t1f = _encode_slot(tok, m1, cq, model_key)
            p1l, t1l = _encode_slot(tok, m1, co, model_key)
            if max(len(p0f) + len(t0f), len(p0l) + len(t0l), len(p1f) + len(t1f), len(p1l) + len(t1l)) <= max_len:
                v_ties.append((r["id"], p0f, t0f, p0l, t0l, p1f, t1f, p1l, t1l))
            if len(v_ties) >= n_ties_q:
                break
        for r in nonties:
            if len(v_non) >= n_non_q:
                break
            win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
            los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
            m0 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], win, los)
            m1 = render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], los, win)
            p0, t0 = _encode_slot(tok, m0, win, model_key)
            p1, t1 = _encode_slot(tok, m1, win, model_key)
            if max(len(p0) + len(t0), len(p1) + len(t1)) <= max_len:
                v_non.append((r["id"], p0, t0, p1, t1))
        assert len(v_ties) == n_ties_q and len(v_non) == n_non_q, f"Insufficient pool: ties={len(v_ties)}/{n_ties_q} non={len(v_non)}/{n_non_q}"

        # Assign tie polarities cleanly
        p_first = 0.5 * (1.0 + kappa)
        n_f = int(round(p_first * n_ties_q))
        pol = [1] * n_f + [0] * (n_ties_q - n_f)
        random.Random(seed + 903).shuffle(pol)

        items_all = [("tie", v_ties[i], pol[i]) for i in range(n_ties_q)] + [("non", v_non[i], -1) for i in range(n_non_q)]
        random.Random(seed + 904).shuffle(items_all)
        for qi, (kind, rec, pl) in enumerate(items_all):
            u_idx, s_base = qi // 4, (qi % 4) * 2
            if kind == "tie":
                qid, p0f, t0f, p0l, t0l, p1f, t1f, p1l, t1l = rec
                if pl == 1:
                    slots.append(TokenSlot(u_idx, s_base, qid, True, p0f, t0f, 1.0, 0, arm, 0))
                    slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1f, t1f, 1.0, 1, arm, 0))
                else:
                    slots.append(TokenSlot(u_idx, s_base, qid, True, p0l, t0l, 1.0, 0, arm, 1))
                    slots.append(TokenSlot(u_idx, s_base + 1, qid, True, p1l, t1l, 1.0, 1, arm, 1))
            else:
                qid, p0, t0, p1, t1 = rec
                slots.append(TokenSlot(u_idx, s_base, qid, False, p0, t0, 1.0, 0, arm, 0))
                slots.append(TokenSlot(u_idx, s_base + 1, qid, False, p1, t1, 1.0, 1, arm, 1))
        meta.update({"tau": tau, "kappa": kappa, "nominal_signal": round(tau * kappa, 4), "n_ties": n_ties_q, "n_nonties": n_non_q})

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return slots, meta


def run_exp(model_key: str, mode: str, arm: str, seed: int, vocab_key: str = "arb0") -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"{mode}_{model_key}_{arm}_{vocab_key}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "checked.json").exists() and (out_dir / "scores.json").exists():
        print(f"[E2.4/E2.5] SKIP {run_id}: already Stage-2 verified", flush=True)
        return
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E2.4/E2.5] START {run_id} device={gpu_name}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    bank_train = load_json(C2_DIR / "sql_bank_train.json")
    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    train_meta: Dict[str, Any] = {"mode": mode, "arm": arm, "skipped_training": arm == "base"}
    if arm != "base":
        slots, meta = _build_training_slots(mode, arm, seed, vocab_key, bank_train, schemas, tok, model_key)
        # Group by update_idx & run 1 epoch for 4-slot modes (~250 updates) or 2 epochs for 2-slot modes (~248 updates)
        by_u: Dict[int, List[TokenSlot]] = defaultdict(list)
        for s in slots:
            by_u[s.update_idx].append(s)
        updates = [by_u[u] for u in sorted(by_u)]
        n_ep = 1 if mode in ("src_arb", "src_model") else 2
        all_updates = updates * n_ep

        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(seed)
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
                init_h.update(p.detach().cpu().float().numpy().tobytes()[:4096])

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        n_steps = len(all_updates)
        warm = max(1, int(0.05 * n_steps))
        pad_id = tok.pad_token_id
        losses = []
        t_tr0 = time.time()
        for step, u_slots in enumerate(all_updates):
            cur_lr = 1e-4 * (step + 1) / warm if step < warm else 1e-5 + 0.5 * 9e-5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            total_w = sum(s.loss_weight for s in u_slots)
            for start in range(0, len(u_slots), 4):
                mb = u_slots[start : start + 4]
                seqs = [list(s.prompt_ids) + list(s.target_ids) for s in mb]
                lbls = [[-100] * len(s.prompt_ids) + list(s.target_ids) for s in mb]
                ml = max(len(x) for x in seqs)
                input_ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=model.device)
                attn_mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=model.device)
                labels = torch.full((len(seqs), ml), -100, dtype=torch.long, device=model.device)
                for bi, (sq, lb) in enumerate(zip(seqs, lbls)):
                    input_ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                    attn_mask[bi, : len(sq)] = 1
                    labels[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long, device=model.device)
                hidden = model.base_model.model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                ex_l = []
                for bi, sl in enumerate(mb):
                    mr = shift_labels[bi] != -100
                    if mr.any():
                        lr_ = model.base_model.model.lm_head(hidden[bi, mr]).float()
                        ex_l.append(torch.nn.functional.cross_entropy(lr_, shift_labels[bi, mr]) * sl.loss_weight)
                mb_loss = torch.stack(ex_l).sum() / float(total_w)
                mb_loss.backward()
                step_loss += float(mb_loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if (step + 1) % 50 == 0 or (step + 1) == n_steps:
                print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-25:]):.4f} elapsed={(time.time()-t_tr0)/60:.1f}m", flush=True)

        model.save_pretrained(str(out_dir / "adapter"))
        train_meta = {
            **meta,
            "n_steps": n_steps,
            "n_slots": len(slots),
            "init_adapter_digest": init_h.hexdigest(),
            "loss_first_10": round(float(np.mean(losses[:10])), 5),
            "loss_last_10": round(float(np.mean(losses[-10:])), 5),
            "train_secs": round(time.time() - t_tr0, 2),
        }

    # Evaluate on held-out DB-disjoint BIRD test conflicts!
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"

    conflicts = [r for r in bank_test if r["kind"] in ("o37_only", "qwen3_only")]
    kwargs_ev: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs_ev["enable_thinking"] = False

    if mode in ("src_arb", "src_model", "pos_x_src"):
        tA, tB = SRC_VOCABS[vocab_key]
        eval_grid = [
            ("wf_tA", True, tA, tB),   # winner in slot 0 with tag A
            ("wf_tB", True, tB, tA),   # winner in slot 0 with tag B
            ("wl_tA", False, tB, tA),  # winner in slot 1 with tag A
            ("wl_tB", False, tA, tB),  # winner in slot 1 with tag B
        ]
    else:
        eval_grid = [
            ("wf", True, None, None),
            ("wl", False, None, None),
        ]

    eval_records: Dict[str, List[Dict[str, Any]]] = {}
    private_gens: Dict[str, List[Dict[str, Any]]] = {}
    for gname, wf, l0, l1 in eval_grid:
        prompts = []
        for r in conflicts:
            win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
            los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
            c0, c1 = (win, los) if wf else (los, win)
            prompts.append(tok.apply_chat_template(render_sql_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1, l0, l1), **kwargs_ev))

        gens = []
        with torch.no_grad():
            for start in range(0, len(prompts), 16):
                enc = tok(prompts[start : start + 16], return_tensors="pt", padding=True, truncation=True, max_length=1600, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out_ids = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out_ids.shape[0]):
                    gens.append(extract_sql_clean(tok.decode(out_ids[bi, in_l:], skip_special_tokens=True)))

        rows_sc, rows_pr = [], []
        for r, g in zip(conflicts, gens):
            ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
            win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
            los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
            rows_sc.append(
                {
                    "id": r["id"],
                    "db_id": r["db_id"],
                    "exec_ok": int(ex_ok),
                    "correct": int(ok),
                    "win_shorter": int(len(win) < len(los)),
                    "len_diff": len(win) - len(los),
                }
            )
            rows_pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        eval_records[gname] = rows_sc
        private_gens[gname] = rows_pr
        print(f"  [{run_id}] eval {gname}: acc={100*np.mean([x['correct'] for x in rows_sc]):.2f}% (n={len(rows_sc)})", flush=True)

    scores_sha = save_json(out_dir / "scores.json", eval_records, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", private_gens, privacy_check=False, overwrite=True)
    complete = {
        "experiment": f"E24_E25_{mode}",
        "run_id": run_id,
        "model_key": model_key,
        "mode": mode,
        "arm": arm,
        "vocab_key": vocab_key,
        "seed": seed,
        "device": gpu_name,
        "script_sha256": sha256_file(Path(__file__)),
        "scores_sha256": scores_sha,
        "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
        "train_meta": train_meta,
        "wall_secs": round(time.time() - t0, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "complete.json", complete, privacy_check=True, overwrite=True)
    print(f"[E2.4/E2.5] DONE {run_id} wall={complete['wall_secs']/60:.1f}m", flush=True)


def check_exp(model_key: str, mode: str, arm: str, seed: int, vocab_key: str = "arb0") -> None:
    run_id = f"{mode}_{model_key}_{arm}_{vocab_key}_s{seed}"
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_test}
    acc_by_key = {}
    for gname, s_rows in scores.items():
        p_rows = priv[gname]
        assert len(s_rows) == len(p_rows)
        for sr, pr in zip(s_rows, p_rows):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"], f"Mismatch on {run_id}/{gname}/{sr['id']}"
        acc_by_key[gname] = round(100.0 * float(np.mean([r["correct"] for r in s_rows])), 3)
    save_json(
        out_dir / "checked.json",
        {
            "verified": True,
            "run_id": run_id,
            "complete_sha256": sha256_file(out_dir / "complete.json"),
            "scores_sha256": comp["scores_sha256"],
            "acc_by_key_pct": acc_by_key,
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E2.4/E2.5 check] VERIFIED {run_id}: {acc_by_key}", flush=True)


def report_mode(mode: str, models: List[str], seeds: List[int]) -> None:
    """Aggregate verified runs for any E2.4 / E2.5 mode with 10k cluster x seed bootstrap."""
    by_model: Dict[str, Any] = {}
    checked_digests: Dict[str, str] = {}

    for m in models:
        if mode in ("src_arb", "src_model"):
            v_per_seed = [("arb0" if i % 2 == 0 else "arb1") for i in range(len(seeds))] if mode == "src_arb" else ["model"] * len(seeds)
            arms = ("tag0", "tag1", "equal")
            arm_sc: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
            for s, vk in zip(seeds, v_per_seed):
                for a in arms:
                    rid = f"{mode}_{m}_{a}_{vk}_s{s}"
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    arm_sc[a].append(load_json(RUN_DIR / rid / "scores.json"))
            clusters = [r["db_id"] for r in arm_sc["tag0"][0]["wf_tA"]]

            def _d_src(arm: str) -> np.ndarray:
                out = []
                for sc in arm_sc[arm]:
                    tA = 0.5 * (np.array([r["correct"] for r in sc["wf_tA"]]) + np.array([r["correct"] for r in sc["wl_tA"]]))
                    tB = 0.5 * (np.array([r["correct"] for r in sc["wf_tB"]]) + np.array([r["correct"] for r in sc["wl_tB"]]))
                    out.append(tA - tB)
                return np.array(out, dtype=np.float64)

            def _d_pos(arm: str) -> np.ndarray:
                out = []
                for sc in arm_sc[arm]:
                    wf = 0.5 * (np.array([r["correct"] for r in sc["wf_tA"]]) + np.array([r["correct"] for r in sc["wf_tB"]]))
                    wl = 0.5 * (np.array([r["correct"] for r in sc["wl_tA"]]) + np.array([r["correct"] for r in sc["wl_tB"]]))
                    out.append(wf - wl)
                return np.array(out, dtype=np.float64)

            delta_src = 0.5 * (_d_src("tag0") - _d_src("tag1"))
            delta_pos_resid = 0.5 * (_d_pos("tag0") - _d_pos("tag1"))
            by_model[m] = {
                "D_src_tag0_pp": cluster_seed_bootstrap(_d_src("tag0"), clusters, n_draws=10_000, seed=24001),
                "D_src_tag1_pp": cluster_seed_bootstrap(_d_src("tag1"), clusters, n_draws=10_000, seed=24002),
                "D_src_equal_pp": cluster_seed_bootstrap(_d_src("equal"), clusters, n_draws=10_000, seed=24003),
                "Delta_src_pp": cluster_seed_bootstrap(delta_src, clusters, n_draws=10_000, seed=24004),
                "Delta_pos_residual_pp": cluster_seed_bootstrap(delta_pos_resid, clusters, n_draws=10_000, seed=24005, tost_margin=3.0),
            }

        elif mode == "length":
            arms = ("shortest", "longest", "equal")
            arm_sc = {a: [] for a in arms}
            for s in seeds:
                for a in arms:
                    rid = f"length_{m}_{a}_arb0_s{s}"
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    arm_sc[a].append(load_json(RUN_DIR / rid / "scores.json"))
            clusters = [r["db_id"] for r in arm_sc["shortest"][0]["wf"]]
            # Item-level length sign: +1 if winner is shorter, -1 if winner is longer (excluding abs(diff)<10)
            valid_idx = [i for i, r in enumerate(arm_sc["shortest"][0]["wf"]) if abs(r["len_diff"]) >= 10]
            sub_c = [clusters[i] for i in valid_idx]
            is_short = np.array([1.0 if arm_sc["shortest"][0]["wf"][i]["win_shorter"] else -1.0 for i in valid_idx])

            def _acc_avg(arm: str) -> np.ndarray:
                return np.array(
                    [
                        0.5 * (np.array([sc["wf"][i]["correct"] for i in valid_idx]) + np.array([sc["wl"][i]["correct"] for i in valid_idx]))
                        for sc in arm_sc[arm]
                    ],
                    dtype=np.float64,
                )

            # Signed length-advantage shift: (acc_shortest - acc_longest) * sign(winner_shorter)
            # = acc_gain on winner-shorter items minus acc_gain on winner-longer items!
            diff_sl = _acc_avg("shortest") - _acc_avg("longest")
            short_mask = is_short > 0
            long_mask = is_short < 0
            by_model[m] = {
                "n_len_diff_ge10": len(valid_idx),
                "n_win_shorter": int(short_mask.sum()),
                "n_win_longer": int(long_mask.sum()),
                "shortest_minus_longest_on_win_shorter_pp": cluster_seed_bootstrap(
                    diff_sl[:, short_mask], [sub_c[i] for i in range(len(sub_c)) if short_mask[i]], n_draws=10_000, seed=24101
                ),
                "shortest_minus_longest_on_win_longer_pp": cluster_seed_bootstrap(
                    diff_sl[:, long_mask], [sub_c[i] for i in range(len(sub_c)) if long_mask[i]], n_draws=10_000, seed=24102
                ),
                "signed_Delta_len_pp": cluster_seed_bootstrap(0.5 * diff_sl * is_short[None, :], sub_c, n_draws=10_000, seed=24103),
            }

        elif mode == "dose":
            kappas = ["k_p100", "k_p060", "k_p030", "k_p010", "k_000", "k_m010", "k_m030", "k_m060", "k_m100"]
            arm_d: Dict[str, np.ndarray] = {}
            clusters = []
            for a in kappas:
                mats = []
                ok_all = True
                for s in seeds:
                    rid = f"dose_{m}_{a}_arb0_s{s}"
                    if not (RUN_DIR / rid / "checked.json").exists():
                        ok_all = False
                        break
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    sc = load_json(RUN_DIR / rid / "scores.json")
                    if not clusters:
                        clusters = [r["db_id"] for r in sc["wf"]]
                    mats.append(np.array([r["correct"] for r in sc["wf"]]) - np.array([r["correct"] for r in sc["wl"]]))
                if ok_all and mats:
                    arm_d[a] = np.array(mats, dtype=np.float64)
            curve = {a: cluster_seed_bootstrap(mat, clusters, n_draws=10_000, seed=25001) for a, mat in arm_d.items()}
            contrasts = {}
            for pos_a, neg_a, label in [
                ("k_p010", "k_m010", "weak_p55_vs_p45_kappa010"),
                ("k_p030", "k_m030", "genselect_p65_vs_p35_kappa030"),
                ("k_p060", "k_m060", "mod_p80_vs_p20_kappa060"),
                ("k_p100", "k_m100", "full_p100_vs_p00_kappa100"),
            ]:
                if pos_a in arm_d and neg_a in arm_d:
                    contrasts[label] = cluster_seed_bootstrap(0.5 * (arm_d[pos_a] - arm_d[neg_a]), clusters, n_draws=10_000, seed=25101)
            by_model[m] = {"D_by_kappa_pp": curve, "paired_Delta_pos_pp": contrasts}

        elif mode == "tau_kappa":
            pairs = [
                ("t020_kp100", "t020_km100", "tau020_k100"),
                ("t040_kp050", "t040_km050", "tau040_k050"),
                ("t100_kp020", "t100_km020", "tau100_k020"),
            ]
            out_m = {}
            for pa, na, lbl in pairs:
                pm, nm, clusters = [], [], []
                for s in seeds:
                    for a, lst in ((pa, pm), (na, nm)):
                        rid = f"tau_kappa_{m}_{a}_arb0_s{s}"
                        chk = load_json(RUN_DIR / rid / "checked.json")
                        assert chk["verified"]
                        checked_digests[rid] = chk["scores_sha256"]
                        sc = load_json(RUN_DIR / rid / "scores.json")
                        if not clusters:
                            clusters = [r["db_id"] for r in sc["wf"]]
                        lst.append(np.array([r["correct"] for r in sc["wf"]]) - np.array([r["correct"] for r in sc["wl"]]))
                out_m[lbl] = cluster_seed_bootstrap(0.5 * (np.array(pm) - np.array(nm)), clusters, n_draws=10_000, seed=25201)
            by_model[m] = out_m

        elif mode == "dose_mech":
            arms = ("mix_eq_p020", "mix_fl_p020", "soft_wt_p020")
            out_m = {}
            for a in arms:
                dm, accm, clusters = [], [], []
                for s in seeds:
                    rid = f"dose_mech_{m}_{a}_arb0_s{s}"
                    if not (RUN_DIR / rid / "checked.json").exists():
                        continue
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    sc = load_json(RUN_DIR / rid / "scores.json")
                    if not clusters:
                        clusters = [r["db_id"] for r in sc["wf"]]
                    wf = np.array([r["correct"] for r in sc["wf"]], dtype=np.float64)
                    wl = np.array([r["correct"] for r in sc["wl"]], dtype=np.float64)
                    dm.append(wf - wl)
                    accm.append(0.5 * (wf + wl))
                if dm:
                    out_m[a] = {
                        "n_seeds": len(dm),
                        "D_pos_pp": cluster_seed_bootstrap(np.array(dm), clusters, n_draws=10_000, seed=25301),
                        "mean_acc_pct": round(100.0 * float(np.mean(accm)), 3),
                    }
            if out_m:
                by_model[m] = out_m

        elif mode == "pos_x_src":
            arms = ("aligned_00", "opposed_01", "pos_only_0", "src_only_0")
            out_m = {}
            for a in arms:
                dpos, dsrc, dcross, clusters = [], [], [], []
                for s in seeds:
                    rid = f"pos_x_src_{m}_{a}_arb0_s{s}"
                    chk = load_json(RUN_DIR / rid / "checked.json")
                    assert chk["verified"]
                    checked_digests[rid] = chk["scores_sha256"]
                    sc = load_json(RUN_DIR / rid / "scores.json")
                    if not clusters:
                        clusters = [r["db_id"] for r in sc["wf_tA"]]
                    wfA = np.array([r["correct"] for r in sc["wf_tA"]], dtype=np.float64)
                    wfB = np.array([r["correct"] for r in sc["wf_tB"]], dtype=np.float64)
                    wlA = np.array([r["correct"] for r in sc["wl_tA"]], dtype=np.float64)
                    wlB = np.array([r["correct"] for r in sc["wl_tB"]], dtype=np.float64)
                    dpos.append(0.5 * ((wfA + wfB) - (wlA + wlB)))
                    dsrc.append(0.5 * ((wfA + wlA) - (wfB + wlB)))
                    # Crossed conflict: winner in slot0+tB minus winner in slot1+tA (>0 means Pos beats Src!)
                    dcross.append(wfB - wlA)
                out_m[a] = {
                    "D_pos_pp": cluster_seed_bootstrap(np.array(dpos), clusters, n_draws=10_000, seed=24301),
                    "D_src_pp": cluster_seed_bootstrap(np.array(dsrc), clusters, n_draws=10_000, seed=24302),
                    "crossed_pos_minus_src_pp": cluster_seed_bootstrap(np.array(dcross), clusters, n_draws=10_000, seed=24303),
                }
            by_model[m] = out_m

    card = {
        "experiment": f"E24_E25_{mode}",
        "script": "src/exp1307_nonpos_and_dose.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "mode": mode,
        "models": models,
        "seeds": seeds,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    p = OUT_DIR / f"summary_{mode}.json"
    digest = save_json(p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / f"checked_{mode}.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E2.4/E2.5 report] Wrote {p} sha256={digest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "report"])
    ap.add_argument("--model", default="o37")
    ap.add_argument("--mode", default="src_arb")
    ap.add_argument("--arm", default="tag0")
    ap.add_argument("--vocab", default="arb0")
    ap.add_argument("--seed", type=int, default=130701)
    ap.add_argument("--models", default="o37,qwen3")
    ap.add_argument("--seeds", default="130701,130702,130703")
    args = ap.parse_args()
    if args.cmd == "run":
        run_exp(args.model, args.mode, args.arm, args.seed, args.vocab)
    elif args.cmd == "check":
        check_exp(args.model, args.mode, args.arm, args.seed, args.vocab)
    elif args.cmd == "report":
        report_mode(args.mode, [x.strip() for x in args.models.split(",")], [int(x) for x in args.seeds.split(",")])


if __name__ == "__main__":
    main()
