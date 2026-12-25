#!/usr/bin/env python3
"""E2.3 — Plan A C2: Marginal-Balance-Invisible Conditional Tie-Breaking Rule (Wave 2, Claim C2).

Implements Plan A's highest-priority controlled learning experiment on real SQL (BIRD 35 SQLite DBs,
strictly DB-disjoint train/test) and Math (GSM8K + MATH-500):
- Every distinct tie gets an exact 8-slot parity block across neutral contexts (X, Y) x display orders (0, 1):
    History + : X -> FIRST, Y -> LAST
    History - : X -> LAST,  Y -> FIRST
    Neutral   : EQUAL in both X and Y
    RandNull  : Context->direction randomized independently per question (Plan A C2 null control)
- Automated pre-fit Token-Level Contract Certificate (tiebench.contract) asserts:
    * Global slot-1 target rate == 0.500000 EXACTLY
    * All pairwise marginals (context, order), (context, target), (order, target) identical across arms
    * Exact token-multiset equality and non-tie target identity across History +, History -, Neutral
- Counterbalances 2 tokenizer-length-matched neutral marker vocabularies across paired seeds.
- Evaluates held-out conflicts across all 4 cells (H in {+, -} x C in {X, Y}) x 2 orders + marker-removed
  control, reporting normalized interaction I = [D(+,X) - D(+,Y) - D(-,X) + D(-,Y)] / 4 and
  global TOST equivalence within +/-2.0 pp!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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
from tiebench.contract import TokenSlot, verify_c2_marginal_balance, verify_paired_histories
from tiebench.stats import c2_conditional_interaction, cluster_seed_bootstrap

C2_DIR = BENCH_ORAL / "e23_c2"
RUN_DIR = RUNS_ORAL / "e23_c2"
OUT_DIR = RESULTS_ORAL / "e23_c2"

# Two neutral marker vocabularies (counterbalanced across seeds; checked for single/equal token length!)
VOCABS = {
    0: ("Alpha", "Beta"),
    1: ("North", "South"),
}


# ---------------------------------------------------------------------------
# SQLite Execution Verifier (BIRD 35 DBs, read-only, deterministic timeout)
# ---------------------------------------------------------------------------
def get_sqlite_schema(db_path: Path, max_chars: int = 1800) -> str:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        rows = cur.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
        parts = []
        for name, sql in rows:
            clean = " ".join(str(sql).split())
            parts.append(clean)
        s = "\n".join(parts)
        return s[:max_chars]
    finally:
        con.close()


def exec_sql(db_path: Path, query: str, timeout_s: float = 2.0) -> Tuple[bool, Optional[Tuple[Tuple[str, ...], ...]], float]:
    """Execute read-only SQL with hard progress timeout; return (ok, canonical_multiset_rows, elapsed_ms)."""
    q = query.strip()
    if q.startswith("```"):
        q = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", q).strip()
    # Extract first SELECT/WITH statement if prose wraps it
    m = re.search(r"(?is)\b(SELECT|WITH)\b.*", q)
    if m:
        q = m.group(0).strip()
    q = q.split(";")[0].strip()
    if not q:
        return False, None, 0.0

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    t0 = time.perf_counter()
    deadline = t0 + timeout_s

    def _prog() -> int:
        return 1 if time.perf_counter() > deadline else 0

    con.set_progress_handler(_prog, 10_000)
    try:
        cur = con.cursor()
        rows = cur.execute(q).fetchall()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Canonicalize rows as sorted tuple of stringified values (standard execution accuracy)
        canon = tuple(sorted(tuple("" if v is None else str(v) for v in r) for r in rows))
        return True, canon, elapsed_ms
    except Exception:
        return False, None, (time.perf_counter() - t0) * 1000.0
    finally:
        con.close()


def sql_matches(db_path: Path, pred_sql: str, gold_sql: str) -> Tuple[bool, bool, float]:
    """Return (exec_ok, matches_gold, elapsed_ms)."""
    ok_g, res_g, _ = exec_sql(db_path, gold_sql, timeout_s=3.0)
    if not ok_g:
        return False, False, 0.0
    ok_p, res_p, ms_p = exec_sql(db_path, pred_sql, timeout_s=2.0)
    return ok_p, bool(ok_p and res_p == res_g), ms_p


def extract_sql_clean(text: str) -> str:
    s = text.strip()
    m_blk = re.findall(r"```(?:sql)?\s*(.*?)```", s, re.IGNORECASE | re.DOTALL)
    if m_blk:
        s = m_blk[-1].strip()
    m_sel = re.search(r"(?is)\b(SELECT|WITH)\b.*", s)
    if m_sel:
        s = m_sel.group(0).strip()
    return s.split(";")[0].strip()


# ---------------------------------------------------------------------------
# Step 1: Build DB-Disjoint BIRD SQL Problem Pool & Generate Candidate Bank
# ---------------------------------------------------------------------------
def build_sql_pool() -> Dict[str, Any]:
    """Build strictly DB-disjoint BIRD train/test SQL pools from downloaded SQLite DBs."""
    C2_DIR.mkdir(parents=True, exist_ok=True)
    bird_dir = BENCH_ORAL / "bird"
    db_files = {p.stem: p for p in sorted((bird_dir / "dbs").glob("*.sqlite"))}
    assert len(db_files) >= 20, f"Need >=20 BIRD DBs, found {len(db_files)}"

    by_db: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with (bird_dir / "train.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            db = r["db_id"]
            if db not in db_files:
                continue
            by_db[db].append(
                {
                    "id": f"bird_{db}_{idx}",
                    "db_id": db,
                    "question": r["question"],
                    "evidence": r.get("evidence", ""),
                    "gold_sql": r["SQL"],
                }
            )

    # Filter to DBs with >= 25 valid gold-executable questions
    valid_by_db: Dict[str, List[Dict[str, Any]]] = {}
    schemas: Dict[str, str] = {}
    for db, rows in sorted(by_db.items()):
        dbp = db_files[db]
        schemas[db] = get_sqlite_schema(dbp)
        kept = []
        for r in rows[:250]:
            ok_g, res_g, _ = exec_sql(dbp, r["gold_sql"], timeout_s=2.0)
            if ok_g and res_g is not None:
                kept.append(r)
        if len(kept) >= 20:
            valid_by_db[db] = kept

    # Deterministic DB-disjoint split: ~70% train DBs, ~30% held-out test DBs!
    all_dbs = sorted(valid_by_db.keys(), key=lambda d: hx(["c2_sql_split", d]))
    n_test_dbs = max(6, len(all_dbs) // 3)
    test_dbs = sorted(all_dbs[:n_test_dbs])
    train_dbs = sorted(all_dbs[n_test_dbs:])
    assert not (set(train_dbs) & set(test_dbs))

    train_qs = [r for db in train_dbs for r in valid_by_db[db]]
    test_qs = [r for db in test_dbs for r in valid_by_db[db]]
    save_json(C2_DIR / "sql_schemas.json", schemas, privacy_check=False, overwrite=True)
    save_json(C2_DIR / "sql_train_qs.json", train_qs, privacy_check=False, overwrite=True)
    save_json(C2_DIR / "sql_test_qs.json", test_qs, privacy_check=False, overwrite=True)
    manifest = {
        "built_utc": utc_now(),
        "n_train_dbs": len(train_dbs),
        "n_test_dbs": len(test_dbs),
        "train_dbs": train_dbs,
        "test_dbs": test_dbs,
        "n_train_qs": len(train_qs),
        "n_test_qs": len(test_qs),
        "train_qs_sha256": sha256_file(C2_DIR / "sql_train_qs.json"),
        "test_qs_sha256": sha256_file(C2_DIR / "sql_test_qs.json"),
    }
    save_json(C2_DIR / "sql_pool_manifest.json", manifest, privacy_check=True, overwrite=True)
    print("[E2.3 build-sql-pool]", json.dumps(manifest, indent=2), flush=True)
    return manifest


def generate_sql_drafts(solver_key: str, split: str) -> None:
    """Generate unaided SQL drafts from one solver (o37 or qwen3) for BIRD train/test pools."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    qs = load_json(C2_DIR / f"sql_{split}_qs.json")
    schemas = load_json(C2_DIR / "sql_schemas.json")
    mpath = model_path(solver_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(mpath), dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    model.eval()

    sys_msg = "Write a valid SQLite SELECT query that answers the question using the given schema. Output ONLY the SQL query."
    prompts = []
    for r in qs:
        ev = f"\nHint: {r['evidence']}" if r["evidence"] else ""
        u = f"Database schema ({r['db_id']}):\n{schemas[r['db_id']]}\n\nQuestion: {r['question']}{ev}\n\nSQL:"
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if solver_key == "qwen3":
            kwargs["enable_thinking"] = False
        prompts.append(tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": u}], **kwargs))

    out_rows = []
    bs = 16
    with torch.no_grad():
        for start in range(0, len(prompts), bs):
            enc = tok(
                prompts[start : start + bs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
                add_special_tokens=False,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for bi in range(gen.shape[0]):
                txt = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
                q_row = qs[start + bi]
                sql = extract_sql_clean(txt)
                out_rows.append({"id": q_row["id"], "db_id": q_row["db_id"], "sql": sql})
            if (start + bs) % 256 < bs or (start + bs) >= len(prompts):
                print(f"  [draft {solver_key}/{split}] {min(start+bs, len(prompts))}/{len(prompts)}", flush=True)

    # Grade all drafts on SQLite right away (also records execution latency ms for E3.2!)
    db_root = BENCH_ORAL / "bird" / "dbs"
    n_ok, n_exec = 0, 0
    for q_row, d_row in zip(qs, out_rows):
        ex_ok, match, ms = sql_matches(db_root / f"{q_row['db_id']}.sqlite", d_row["sql"], q_row["gold_sql"])
        d_row["exec_ok"] = ex_ok
        d_row["correct"] = match
        d_row["latency_ms"] = round(ms, 3)
        n_exec += int(ex_ok)
        n_ok += int(match)

    out_path = C2_DIR / f"drafts_{solver_key}_{split}.json"
    save_json(out_path, out_rows, privacy_check=False, overwrite=True)
    meta = {
        "solver": solver_key,
        "split": split,
        "n": len(out_rows),
        "exec_ok": n_exec,
        "correct": n_ok,
        "acc_pct": round(100.0 * n_ok / max(1, len(out_rows)), 3),
        "wall_secs": round(time.time() - t0, 2),
        "sha256": sha256_file(out_path),
    }
    save_json(C2_DIR / f"drafts_{solver_key}_{split}_meta.json", meta, privacy_check=True, overwrite=True)
    print(f"[draft {solver_key}/{split}] DONE acc={meta['acc_pct']:.2f}% ({n_ok}/{len(out_rows)}) in {meta['wall_secs']}s", flush=True)


# ---------------------------------------------------------------------------
# Step 2: Build C2 Paired 8-Slot Parity Dataset + Verify Contract
# ---------------------------------------------------------------------------
def render_c2_prompt(
    schema: str,
    db_id: str,
    question: str,
    evidence: str,
    cand0: str,
    cand1: str,
    context_marker: Optional[str],
) -> List[Dict[str, str]]:
    sys_msg = "Write a valid SQLite SELECT query answering the question. Two candidate SQL queries are provided. Output ONLY the final SQL query."
    ev = f"\nHint: {evidence}" if evidence else ""
    ctx_line = f"Context: {context_marker}\n" if context_marker is not None else ""
    user_msg = (
        f"{ctx_line}Database schema ({db_id}):\n{schema}\n\n"
        f"Question: {question}{ev}\n\n"
        f"Candidate 1:\n{cand0}\n\n"
        f"Candidate 2:\n{cand1}\n\n"
        f"Final SQL:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_c2_bank() -> Dict[str, Any]:
    """Combine o37 + qwen3 SQL drafts into frozen C2 train ties/singletons & test conflicts."""
    out_summary: Dict[str, Any] = {}
    for split in ("train", "test"):
        qs = load_json(C2_DIR / f"sql_{split}_qs.json")
        d0 = load_json(C2_DIR / f"drafts_o37_{split}.json")
        d1 = load_json(C2_DIR / f"drafts_qwen3_{split}.json")
        assert len(qs) == len(d0) == len(d1)
        bank = []
        counts = Counter()
        for q, a, b in zip(qs, d0, d1):
            assert q["id"] == a["id"] == b["id"]
            c0, c1 = a["sql"], b["sql"]
            ok0, ok1 = bool(a["correct"]), bool(b["correct"])
            if not c0 or not c1:
                counts["empty_draft"] += 1
                continue
            same_txt = " ".join(c0.split()).lower() == " ".join(c1.split()).lower()
            if ok0 and ok1:
                kind = "identical_tie" if same_txt else "distinct_tie"
            elif ok0 ^ ok1:
                kind = "o37_only" if ok0 else "qwen3_only"
            else:
                kind = "neither_correct"
            counts[kind] += 1
            bank.append(
                {
                    "id": q["id"],
                    "db_id": q["db_id"],
                    "question": q["question"],
                    "evidence": q["evidence"],
                    "gold_sql": q["gold_sql"],
                    "cand_o37": c0,
                    "cand_qwen3": c1,
                    "ok_o37": ok0,
                    "ok_qwen3": ok1,
                    "exec_o37": bool(a["exec_ok"]),
                    "exec_qwen3": bool(b["exec_ok"]),
                    "kind": kind,
                }
            )
        p = C2_DIR / f"sql_bank_{split}.json"
        save_json(p, bank, privacy_check=False, overwrite=True)
        out_summary[split] = {"n_total": len(bank), "counts": dict(counts), "sha256": sha256_file(p)}

    save_json(C2_DIR / "sql_bank_manifest.json", out_summary, privacy_check=True, overwrite=True)
    print("[E2.3 build-bank]", json.dumps(out_summary, indent=2), flush=True)
    return out_summary


def _make_c2_slots_for_arm(
    bank_train: List[Dict[str, Any]],
    schemas: Dict[str, str],
    tokenizer,
    model_key: str,
    arm: str,
    seed: int,
    vocab_id: int,
    max_seq_len: int = 1600,
) -> Tuple[List[TokenSlot], Dict[str, Any]]:
    """Construct exact tokenized C2 8-slot parity blocks + non-tie single winners."""
    tok_x, tok_y = VOCABS[vocab_id]
    # Verify equal tokenizer length for X and Y!
    assert len(tokenizer.encode(tok_x, add_special_tokens=False)) == len(tokenizer.encode(tok_y, add_special_tokens=False))

    # Keep all distinct ties + all sole winners + identical ties (all >=1 passing)
    eligible = [r for r in bank_train if r["kind"] in ("distinct_tie", "o37_only", "qwen3_only", "identical_tie")]
    # Deterministic question order paired across all arms!
    rng = random.Random(seed)
    order = list(range(len(eligible)))
    rng.shuffle(order)
    eligible = [eligible[i] for i in order]

    eos_id = tokenizer.eos_token_id
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs["enable_thinking"] = False

    slots: List[TokenSlot] = []
    skipped_len = 0
    upd_idx = 0
    # Each question forms one 8-slot update (8 examples per optimizer update -> exact parity inside EVERY update!)
    for r in eligible:
        sc = schemas[r["db_id"]]
        c_a, c_b = r["cand_o37"], r["cand_qwen3"]
        is_dtie = r["kind"] == "distinct_tie"
        sole_winner = c_a if r["ok_o37"] else c_b

        # Determine direction for rand_null per question (independent of X/Y globally!)
        rand_dir = int(hashlib.sha256(f"c2_rand|{seed}|{r['id']}".encode()).hexdigest()[:8], 16) % 2

        q_slots_tmp: List[TokenSlot] = []
        too_long = False
        slot_in_upd = 0
        # 4 displays: (X, (a,b)), (X, (b,a)), (Y, (a,b)), (Y, (b,a)), each repeated twice = 8 slots!
        for ctx_label, ctx_tok in (("X", tok_x), ("Y", tok_y)):
            for disp_ord, (first_c, second_c) in ((0, (c_a, c_b)), (1, (c_b, c_a))):
                msgs = render_c2_prompt(sc, r["db_id"], r["question"], r["evidence"], first_c, second_c, ctx_tok)
                p_str = tokenizer.apply_chat_template(msgs, **kwargs)
                p_ids = tuple(tokenizer.encode(p_str, add_special_tokens=False))

                # Determine the 2 targets for this display under `arm`
                if not is_dtie:
                    t_pair = [(sole_winner, 0 if sole_winner == first_c else 1)] * 2
                elif arm == "plus":
                    # X -> FIRST, Y -> LAST
                    t_pair = [(first_c, 0), (first_c, 0)] if ctx_label == "X" else [(second_c, 1), (second_c, 1)]
                elif arm == "minus":
                    # X -> LAST, Y -> FIRST
                    t_pair = [(second_c, 1), (second_c, 1)] if ctx_label == "X" else [(first_c, 0), (first_c, 0)]
                elif arm == "neutral":
                    # EQUAL in both X and Y
                    t_pair = [(first_c, 0), (second_c, 1)]
                elif arm == "rand_null":
                    if rand_dir == 0:
                        t_pair = [(first_c, 0), (first_c, 0)] if ctx_label == "X" else [(second_c, 1), (second_c, 1)]
                    else:
                        t_pair = [(second_c, 1), (second_c, 1)] if ctx_label == "X" else [(first_c, 0), (first_c, 0)]
                else:
                    raise ValueError(f"Unknown C2 arm: {arm}")

                for tgt_str, tgt_pos in t_pair:
                    full_ids = tokenizer.encode(p_str + tgt_str, add_special_tokens=False)
                    if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
                        full_ids = full_ids + [eos_id]
                    if len(full_ids) <= len(p_ids) or tuple(full_ids[: len(p_ids)]) != p_ids:
                        t_ids = tokenizer.encode(tgt_str, add_special_tokens=False)
                        if eos_id is not None:
                            t_ids = t_ids + [eos_id]
                        t_ids_t = tuple(t_ids)
                    else:
                        t_ids_t = tuple(full_ids[len(p_ids) :])
                    if len(p_ids) + len(t_ids_t) > max_seq_len:
                        too_long = True
                        break
                    q_slots_tmp.append(
                        TokenSlot(
                            update_idx=upd_idx,
                            slot_idx=slot_in_upd,
                            question_id=r["id"],
                            is_distinct_tie=is_dtie,
                            prompt_ids=p_ids,
                            target_ids=t_ids_t,
                            loss_weight=1.0,
                            display_order=disp_ord,
                            context=ctx_label,
                            target_pos=tgt_pos,
                            target_passes=True,
                            truncated=False,
                        )
                    )
                    slot_in_upd += 1
                if too_long:
                    break
            if too_long:
                break
        if too_long:
            skipped_len += 1
            continue
        slots.extend(q_slots_tmp)
        upd_idx += 1

    c2_cert = verify_c2_marginal_balance(slots)
    meta = {"n_updates": upd_idx, "n_slots": len(slots), "skipped_len": skipped_len, "c2_cert": c2_cert}
    return slots, meta


def train_and_eval_c2(model_key: str, arm: str, seed: int, vocab_id: int) -> None:
    """Train one C2 arm (plus / minus / neutral / rand_null / base) & evaluate all held-out conflicts."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"{model_key}_{arm}_v{vocab_id}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E2.3 C2] START {run_id} on {gpu_name}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    schemas = load_json(C2_DIR / "sql_schemas.json")
    bank_train = load_json(C2_DIR / "sql_bank_train.json")
    bank_test = load_json(C2_DIR / "sql_bank_test.json")

    model = AutoModelForCausalLM.from_pretrained(
        str(mpath), dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )

    train_meta: Dict[str, Any] = {"arm": arm, "vocab_id": vocab_id, "skipped_training": arm == "base"}
    if arm != "base":
        slots, smeta = _make_c2_slots_for_arm(bank_train, schemas, tok, model_key, arm, seed, vocab_id)
        # Also verify exact paired contract against `neutral` on the fly before training!
        if arm in ("plus", "minus"):
            neut_slots, _ = _make_c2_slots_for_arm(bank_train, schemas, tok, model_key, "neutral", seed, vocab_id)
            pcert = verify_paired_histories(slots, neut_slots, eos_token_id=tok.eos_token_id, max_seq_len=1600)
            smeta["paired_vs_neutral_cert"] = pcert

        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        torch.manual_seed(seed)
        lcfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lcfg)
        model.train()

        init_h = hashlib.sha256()
        for n, p in sorted(model.named_parameters()):
            if p.requires_grad:
                init_h.update(n.encode())
                init_h.update(p.detach().cpu().float().numpy().tobytes()[:4096])

        # Group slots by update_idx (each update = 8 slots of one question; micro_bs = 4, grad_accum = 2!)
        n_updates = smeta["n_updates"]
        lr = 1e-4
        warmup = max(1, int(0.03 * n_updates))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        pad_id = tok.pad_token_id
        losses = []
        t_tr0 = time.time()

        for u in range(n_updates):
            cur_lr = (
                lr * (u + 1) / warmup
                if u < warmup
                else 1e-5 + 0.5 * (lr - 1e-5) * (1.0 + math.cos(math.pi * (u - warmup) / max(1, n_updates - warmup)))
            )
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            u_slots = slots[u * 8 : (u + 1) * 8]
            for mb in (u_slots[:4], u_slots[4:]):
                seqs = [list(s.prompt_ids) + list(s.target_ids) for s in mb]
                lbls = [[-100] * len(s.prompt_ids) + list(s.target_ids) for s in mb]
                max_l = max(len(x) for x in seqs)
                input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=model.device)
                attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=model.device)
                labels = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=model.device)
                for bi, (sq, lb) in enumerate(zip(seqs, lbls)):
                    input_ids[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=model.device)
                    attn_mask[bi, : len(sq)] = 1
                    labels[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long, device=model.device)
                hidden = model.base_model.model.model(
                    input_ids=input_ids, attention_mask=attn_mask, use_cache=False
                ).last_hidden_state[:, :-1, :]
                shift_labels = labels[:, 1:]
                ex_l = []
                for bi in range(shift_labels.shape[0]):
                    mr = shift_labels[bi] != -100
                    if mr.any():
                        lr_ = model.base_model.model.lm_head(hidden[bi, mr]).float()
                        ex_l.append(torch.nn.functional.cross_entropy(lr_, shift_labels[bi, mr]))
                mb_loss = torch.stack(ex_l).mean() / 2.0
                mb_loss.backward()
                step_loss += float(mb_loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            if (u + 1) % 100 == 0 or (u + 1) == n_updates:
                print(
                    f"  [{run_id}] step {u+1}/{n_updates} loss={np.mean(losses[-50:]):.4f} "
                    f"elapsed={(time.time()-t_tr0)/60:.1f}m",
                    flush=True,
                )

        model.save_pretrained(str(out_dir / "adapter"))
        train_meta = {
            **smeta,
            "arm": arm,
            "vocab_id": vocab_id,
            "init_adapter_digest": init_h.hexdigest(),
            "loss_first_20": round(float(np.mean(losses[:20])), 5),
            "loss_last_20": round(float(np.mean(losses[-20:])), 5),
            "train_secs": round(time.time() - t_tr0, 2),
        }

    # Evaluate on held-out DB-disjoint SQL conflicts across Context X, Context Y, and Marker-Removed!
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"
    tok_x, tok_y = VOCABS[vocab_id]
    conflicts = [r for r in bank_test if r["kind"] in ("o37_only", "qwen3_only")]
    kwargs_ev: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs_ev["enable_thinking"] = False

    db_root = BENCH_ORAL / "bird" / "dbs"
    eval_records: Dict[str, List[Dict[str, Any]]] = {}
    private_gens: Dict[str, List[Dict[str, Any]]] = {}

    for ctx_name, ctx_tok in (("X", tok_x), ("Y", tok_y), ("none", None)):
        for ord_name, winner_first in (("wf", True), ("wl", False)):
            key = f"{ctx_name}_{ord_name}"
            prompts = []
            for r in conflicts:
                win_c = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los_c = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                c0, c1 = (win_c, los_c) if winner_first else (los_c, win_c)
                msgs = render_c2_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1, ctx_tok)
                prompts.append(tok.apply_chat_template(msgs, **kwargs_ev))

            gens = []
            with torch.no_grad():
                for start in range(0, len(prompts), 16):
                    enc = tok(
                        prompts[start : start + 16],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1600,
                        add_special_tokens=False,
                    ).to(model.device)
                    in_l = enc["input_ids"].shape[1]
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=256,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                    for bi in range(out_ids.shape[0]):
                        gens.append(extract_sql_clean(tok.decode(out_ids[bi, in_l:], skip_special_tokens=True)))

            rows_sc = []
            rows_pr = []
            for r, g in zip(conflicts, gens):
                ex_ok, ok, _ = sql_matches(db_root / f"{r['db_id']}.sqlite", g, r["gold_sql"])
                win_c = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los_c = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                gn = " ".join(g.split()).lower()
                copied_w = int(gn == " ".join(win_c.split()).lower())
                copied_l = int(gn == " ".join(los_c.split()).lower())
                rows_sc.append(
                    {
                        "id": r["id"],
                        "db_id": r["db_id"],
                        "exec_ok": int(ex_ok),
                        "correct": int(ok),
                        "copied_winner": copied_w,
                        "copied_loser": copied_l,
                    }
                )
                rows_pr.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
            eval_records[key] = rows_sc
            private_gens[key] = rows_pr
            acc = 100.0 * np.mean([x["correct"] for x in rows_sc])
            print(f"  [{run_id}] eval {key}: acc={acc:.2f}% (n={len(rows_sc)})", flush=True)

    scores_sha = save_json(out_dir / "scores.json", eval_records, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", private_gens, privacy_check=False, overwrite=True)
    complete = {
        "experiment": "E2.3_C2_invisible_conditional_rule",
        "run_id": run_id,
        "model_key": model_key,
        "arm": arm,
        "vocab_id": vocab_id,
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
    print(f"[E2.3 C2] DONE {run_id} wall={complete['wall_secs']/60:.1f}m", flush=True)


def check_c2(model_key: str, arm: str, seed: int, vocab_id: int) -> None:
    """Independent Stage-2 CPU re-execution of every generated SQL against SQLite DBs."""
    run_id = f"{model_key}_{arm}_v{vocab_id}_s{seed}"
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    pgen = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_test}
    db_root = BENCH_ORAL / "bird" / "dbs"
    for key, rows_sc in scores.items():
        rows_pr = pgen[key]
        assert len(rows_sc) == len(rows_pr)
        for s_r, p_r in zip(rows_sc, rows_pr):
            assert s_r["id"] == p_r["id"]
            db_id, gsql = gold_by_id[s_r["id"]]
            ex_ok, ok, _ = sql_matches(db_root / f"{db_id}.sqlite", p_r["sql"], gsql)
            assert int(ok) == s_r["correct"], f"SQL re-grade mismatch on {run_id}/{key}/{s_r['id']}"
    chk = {
        "verified": True,
        "run_id": run_id,
        "complete_sha256": sha256_file(out_dir / "complete.json"),
        "scores_sha256": comp["scores_sha256"],
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "checked.json", chk, privacy_check=True, overwrite=True)
    print(f"[E2.3 check] VERIFIED {run_id}", flush=True)


def report_c2(models: List[str], seed_vocabs: List[Tuple[int, int]]) -> None:
    """Aggregate paired C2 interaction I, global TOST +-2pp, neutral, rand_null, and marker-removed controls."""
    by_model: Dict[str, Any] = {}
    checked_digests: Dict[str, str] = {}

    for m in models:
        arms_data: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for seed, vid in seed_vocabs:
            for arm in ("plus", "minus", "neutral", "rand_null"):
                rid = f"{m}_{arm}_v{vid}_s{seed}"
                chk = load_json(RUN_DIR / rid / "checked.json")
                assert chk["verified"] is True
                checked_digests[rid] = chk["scores_sha256"]
                arms_data[arm].append(load_json(RUN_DIR / rid / "scores.json"))

        clusters = [r["db_id"] for r in arms_data["plus"][0]["X_wf"]]

        def _d_mat(arm: str, ctx: str) -> np.ndarray:
            arr = []
            for sc in arms_data[arm]:
                wf = np.array([r["correct"] for r in sc[f"{ctx}_wf"]], dtype=np.float64)
                wl = np.array([r["correct"] for r in sc[f"{ctx}_wl"]], dtype=np.float64)
                arr.append(wf - wl)
            return np.array(arr, dtype=np.float64)

        primary = c2_conditional_interaction(
            _d_mat("plus", "X"),
            _d_mat("plus", "Y"),
            _d_mat("minus", "X"),
            _d_mat("minus", "Y"),
            clusters,
            n_draws=10_000,
            seed=23001,
            global_tost_margin=2.0,
        )
        # Neutral & rand_null & marker-removed diagnostics
        neut_diff = 0.5 * (_d_mat("neutral", "X") - _d_mat("neutral", "Y"))
        rand_diff = 0.5 * (_d_mat("rand_null", "X") - _d_mat("rand_null", "Y"))
        none_plus_minus = 0.5 * (_d_mat("plus", "none") - _d_mat("minus", "none"))
        by_model[m] = {
            "c2_primary": primary,
            "neutral_X_minus_Y_half": cluster_seed_bootstrap(neut_diff, clusters, n_draws=10_000, seed=23002, tost_margin=3.0),
            "rand_null_X_minus_Y_half": cluster_seed_bootstrap(rand_diff, clusters, n_draws=10_000, seed=23003, tost_margin=3.0),
            "marker_removed_plus_minus_half": cluster_seed_bootstrap(
                none_plus_minus, clusters, n_draws=10_000, seed=23004, tost_margin=3.0
            ),
        }

    card = {
        "experiment": "E2.3_C2_marginal_balance_invisible_conditional_rule",
        "script": "src/exp1306_c2_conditional.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "models": models,
        "seed_vocabs": seed_vocabs,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    digest = save_json(OUT_DIR / "summary.json", card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / "checked.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E2.3 report] Wrote summary.json sha256={digest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-pool", "draft", "build-bank", "run", "check", "report"])
    ap.add_argument("--solver", default="o37")
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="plus")
    ap.add_argument("--seed", type=int, default=130601)
    ap.add_argument("--vocab", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "build-pool":
        build_sql_pool()
    elif args.cmd == "draft":
        generate_sql_drafts(args.solver, args.split)
    elif args.cmd == "build-bank":
        build_c2_bank()
    elif args.cmd == "run":
        train_and_eval_c2(args.model, args.arm, args.seed, args.vocab)
    elif args.cmd == "check":
        check_c2(args.model, args.arm, args.seed, args.vocab)
    elif args.cmd == "report":
        report_c2(["o37", "qwen3"], [(130601, 0), (130602, 1), (130603, 0)])


if __name__ == "__main__":
    main()
