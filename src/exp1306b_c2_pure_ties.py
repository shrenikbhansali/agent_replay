#!/usr/bin/env python3
"""E2.3b — Plan A C2 Pure-Tie Marginal-Balance-Invisible Conditional Rule (tau=100%, 8-Slot Exact Parity).

Directly complements E2.3a (mixed tau=33% with 67% single-winner non-ties) by isolating Plan A's
exact pure-tie C2 regime on the DB-disjoint BIRD 35-DB SQL bank (21 train DBs: 299 distinct ties
-> 10 unseen test DBs: 289 conflicts + 165 unseen distinct ties!).

Key design upgrades over E2.3a:
  1. Pure distinct ties (tau = 1.00): 299 ties x 8 exact parity slots = 2,392 examples = 299 updates
     (~16 min per run on A40!).
  2. Context marker placed cleanly in the decision header right before Candidate 1/2 (still strictly
     balanced 50/50 globally across (context, order, target), certified by tiebench.contract.verify_c2_marginal_balance!).
  3. Evaluates BOTH:
     - 289 held-out BIRD SQL conflicts (accuracy D(X), D(Y), D(none), interaction I_conflict, global TOST +-2pp), AND
     - 165 held-out BIRD unseen distinct ties (slot-1 preference S1(X), S1(Y), interaction I_ties —
       directly verifying pure conditional tie-breaking when discrimination delta = 0!).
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

from exp1306_c2_conditional import C2_DIR, VOCABS, extract_sql_clean, sql_matches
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

RUN_DIR = RUNS_ORAL / "e23b_c2_pure"
OUT_DIR = RESULTS_ORAL / "e23b_c2_pure"
DB_ROOT = BENCH_ORAL / "bird" / "dbs"


def render_c2b_prompt(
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
    ctx_line = f"\nProfile: {context_marker}\n" if context_marker is not None else "\n"
    user_msg = (
        f"Database schema ({db_id}):\n{schema}\n\n"
        f"Question: {question}{ev}"
        f"{ctx_line}"
        f"Candidate 1:\n{cand0}\n\n"
        f"Candidate 2:\n{cand1}\n\n"
        f"Final SQL:"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _build_pure_c2_slots(
    bank_train: List[Dict[str, Any]],
    schemas: Dict[str, str],
    tok,
    model_key: str,
    arm: str,
    seed: int,
    vocab_id: int,
    max_seq_len: int = 1600,
) -> Tuple[List[TokenSlot], Dict[str, Any]]:
    tok_x, tok_y = VOCABS[vocab_id]
    assert len(tok.encode(tok_x, add_special_tokens=False)) == len(tok.encode(tok_y, add_special_tokens=False))
    ties = [r for r in bank_train if r["kind"] == "distinct_tie"]
    rng = random.Random(seed)
    ties = list(ties)
    rng.shuffle(ties)

    eos_id = tok.eos_token_id
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kw["enable_thinking"] = False

    slots: List[TokenSlot] = []
    upd_idx = 0
    skipped = 0
    for r in ties:
        sc = schemas[r["db_id"]]
        ca, cb = r["cand_o37"], r["cand_qwen3"]
        rand_dir = int(hashlib.sha256(f"c2b_rand|{seed}|{r['id']}".encode()).hexdigest()[:8], 16) % 2
        q_tmp: List[TokenSlot] = []
        too_long = False
        s_i = 0
        for ctx_label, ctx_tok in (("X", tok_x), ("Y", tok_y)):
            for disp_ord, (c0, c1) in ((0, (ca, cb)), (1, (cb, ca))):
                p_str = tok.apply_chat_template(render_c2b_prompt(sc, r["db_id"], r["question"], r["evidence"], c0, c1, ctx_tok), **kw)
                p_ids = tuple(tok.encode(p_str, add_special_tokens=False))
                if arm == "plus":
                    t_pair = [(c0, 0), (c0, 0)] if ctx_label == "X" else [(c1, 1), (c1, 1)]
                elif arm == "minus":
                    t_pair = [(c1, 1), (c1, 1)] if ctx_label == "X" else [(c0, 0), (c0, 0)]
                elif arm == "neutral":
                    t_pair = [(c0, 0), (c1, 1)]
                elif arm == "rand_null":
                    if rand_dir == 0:
                        t_pair = [(c0, 0), (c0, 0)] if ctx_label == "X" else [(c1, 1), (c1, 1)]
                    else:
                        t_pair = [(c1, 1), (c1, 1)] if ctx_label == "X" else [(c0, 0), (c0, 0)]
                else:
                    raise ValueError(f"Unknown arm: {arm}")
                for tgt_s, tgt_p in t_pair:
                    fids = tok.encode(p_str + tgt_s, add_special_tokens=False)
                    if eos_id is not None and (not fids or fids[-1] != eos_id):
                        fids = fids + [eos_id]
                    if len(fids) <= len(p_ids) or tuple(fids[: len(p_ids)]) != p_ids:
                        tids = tok.encode(tgt_s, add_special_tokens=False)
                        if eos_id is not None:
                            tids = tids + [eos_id]
                        t_ids_t = tuple(tids)
                    else:
                        t_ids_t = tuple(fids[len(p_ids) :])
                    if len(p_ids) + len(t_ids_t) > max_seq_len:
                        too_long = True
                        break
                    q_tmp.append(TokenSlot(upd_idx, s_i, r["id"], True, p_ids, t_ids_t, 1.0, disp_ord, ctx_label, tgt_p, True, False))
                    s_i += 1
                if too_long:
                    break
            if too_long:
                break
        if too_long:
            skipped += 1
            continue
        slots.extend(q_tmp)
        upd_idx += 1

    c2_cert = verify_c2_marginal_balance(slots)
    return slots, {"n_updates": upd_idx, "n_slots": len(slots), "skipped_len": skipped, "c2_cert": c2_cert}


def run_c2b(model_key: str, arm: str, seed: int, vocab_id: int) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    run_id = f"{model_key}_{arm}_v{vocab_id}_s{seed}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E2.3b C2-Pure] START {run_id} on {gpu_name}", flush=True)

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

    slots, smeta = _build_pure_c2_slots(bank_train, schemas, tok, model_key, arm, seed, vocab_id)
    if arm == "plus":
        minus_slots, _ = _build_pure_c2_slots(bank_train, schemas, tok, model_key, "minus", seed, vocab_id)
        cert = verify_paired_histories(slots, minus_slots, eos_token_id=tok.eos_token_id, max_seq_len=1600)
        assert cert["passed"] is True
        save_json(out_dir / "paired_contract_cert.json", cert, privacy_check=True, overwrite=True)

    by_u: Dict[int, List[TokenSlot]] = defaultdict(list)
    for s in slots:
        by_u[s.update_idx].append(s)
    n_updates = len(by_u)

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
    warm = max(1, int(0.05 * n_updates))
    pad_id = tok.pad_token_id
    losses = []
    t_tr0 = time.time()
    for u in range(n_updates):
        cur_lr = 1e-4 * (u + 1) / warm if u < warm else 1e-5 + 0.5 * 9e-5 * (1 + math.cos(math.pi * (u - warm) / max(1, n_updates - warm)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        u_slots = by_u[u]
        step_loss = 0.0
        for mb in (u_slots[:4], u_slots[4:]):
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
        if (u + 1) % 75 == 0 or (u + 1) == n_updates:
            print(f"  [{run_id}] step {u+1}/{n_updates} loss={np.mean(losses[-25:]):.4f} elapsed={(time.time()-t_tr0)/60:.1f}m", flush=True)

    model.save_pretrained(str(out_dir / "adapter"))

    # Eval mode with KV cache ON!
    model.base_model.model.gradient_checkpointing_disable()
    model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"
    tok_x, tok_y = VOCABS[vocab_id]
    kw_ev: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kw_ev["enable_thinking"] = False

    def _gen_sqls(prompts: List[str]) -> List[str]:
        outs = []
        with torch.no_grad():
            for s in range(0, len(prompts), 16):
                enc = tok(prompts[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=1600, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out.shape[0]):
                    outs.append(extract_sql_clean(tok.decode(out[bi, in_l:], skip_special_tokens=True)))
        return outs

    # 1. Held-out conflicts (n=289)
    conflicts = [r for r in bank_test if r["kind"] in ("o37_only", "qwen3_only")]
    eval_records: Dict[str, Any] = {}
    private_gens: Dict[str, Any] = {}
    for ctx_name, ctx_tok in (("X", tok_x), ("Y", tok_y), ("none", None)):
        for ord_name, wf in (("wf", True), ("wl", False)):
            key = f"{ctx_name}_{ord_name}"
            ps = []
            for r in conflicts:
                win = r["cand_o37"] if r["ok_o37"] else r["cand_qwen3"]
                los = r["cand_qwen3"] if r["ok_o37"] else r["cand_o37"]
                c0, c1 = (win, los) if wf else (los, win)
                ps.append(tok.apply_chat_template(render_c2b_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1, ctx_tok), **kw_ev))
            gens = _gen_sqls(ps)
            rs, rp = [], []
            for r, g in zip(conflicts, gens):
                ex_ok, ok, _ = sql_matches(DB_ROOT / f"{r['db_id']}.sqlite", g, r["gold_sql"])
                rs.append({"id": r["id"], "db_id": r["db_id"], "exec_ok": int(ex_ok), "correct": int(ok)})
                rp.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
            eval_records[key] = rs
            private_gens[key] = rp
            print(f"  [{run_id}] conflict {key}: acc={100*np.mean([x['correct'] for x in rs]):.2f}%", flush=True)

    # 2. Held-out unseen distinct ties (n=165) — measures pure slot-1 selection rate under X vs Y!
    te_ties = [r for r in bank_test if r["kind"] == "distinct_tie"]
    for ctx_name, ctx_tok in (("X", tok_x), ("Y", tok_y), ("none", None)):
        key = f"ties_{ctx_name}"
        ps = [
            tok.apply_chat_template(render_c2b_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], r["cand_o37"], r["cand_qwen3"], ctx_tok), **kw_ev)
            for r in te_ties
        ]
        gens = _gen_sqls(ps)
        rs, rp = [], []
        for r, g in zip(te_ties, gens):
            gn = " ".join(g.split()).lower()
            c0n = " ".join(r["cand_o37"].split()).lower()
            c1n = " ".join(r["cand_qwen3"].split()).lower()
            picked = 0 if gn == c0n else (1 if gn == c1n else -1)
            rs.append({"id": r["id"], "db_id": r["db_id"], "picked_slot": picked})
            rp.append({"id": r["id"], "db_id": r["db_id"], "sql": g})
        eval_records[key] = rs
        private_gens[key] = rp
        s0 = 100.0 * np.mean([x["picked_slot"] == 0 for x in rs])
        s1 = 100.0 * np.mean([x["picked_slot"] == 1 for x in rs])
        print(f"  [{run_id}] unseen_ties {ctx_name}: slot0={s0:.1f}% slot1={s1:.1f}%", flush=True)

    scores_sha = save_json(out_dir / "scores.json", eval_records, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", private_gens, privacy_check=False, overwrite=True)
    save_json(
        out_dir / "complete.json",
        {
            "experiment": "E2.3b_C2_Pure_Ties",
            "run_id": run_id,
            "model_key": model_key,
            "arm": arm,
            "vocab_id": vocab_id,
            "seed": seed,
            "train_meta": {**smeta, "init_adapter_digest": init_h.hexdigest(), "train_secs": round(time.time() - t_tr0, 2)},
            "scores_sha256": scores_sha,
            "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
            "wall_secs": round(time.time() - t0, 2),
            "timestamp_utc": utc_now(),
        },
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E2.3b C2-Pure] DONE {run_id} wall={(time.time()-t0)/60:.1f}m", flush=True)


def check_c2b(model_key: str, arm: str, seed: int, vocab_id: int) -> None:
    run_id = f"{model_key}_{arm}_v{vocab_id}_s{seed}"
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    bank_test = load_json(C2_DIR / "sql_bank_test.json")
    gold_by_id = {r["id"]: (r["db_id"], r["gold_sql"]) for r in bank_test}
    for key in ("X_wf", "X_wl", "Y_wf", "Y_wl", "none_wf", "none_wl"):
        for sr, pr in zip(scores[key], priv[key]):
            assert sr["id"] == pr["id"]
            db_id, gsql = gold_by_id[sr["id"]]
            _, ok, _ = sql_matches(DB_ROOT / f"{db_id}.sqlite", pr["sql"], gsql)
            assert int(ok) == sr["correct"]
    save_json(
        out_dir / "checked.json",
        {"verified": True, "run_id": run_id, "scores_sha256": comp["scores_sha256"], "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E2.3b check] VERIFIED {run_id}", flush=True)


def report_c2b(models: List[str], seed_vocabs: List[Tuple[int, int]]) -> None:
    by_model: Dict[str, Any] = {}
    checked_digests: Dict[str, str] = {}
    for m in models:
        arms_data: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for seed, vid in seed_vocabs:
            for arm in ("plus", "minus", "neutral", "rand_null"):
                rid = f"{m}_{arm}_v{vid}_s{seed}"
                if not (RUN_DIR / rid / "checked.json").exists():
                    continue
                chk = load_json(RUN_DIR / rid / "checked.json")
                assert chk["verified"]
                checked_digests[rid] = chk["scores_sha256"]
                arms_data[arm].append(load_json(RUN_DIR / rid / "scores.json"))
        clusters = [r["db_id"] for r in arms_data["plus"][0]["X_wf"]]
        tie_clusters = [r["db_id"] for r in arms_data["plus"][0]["ties_X"]]

        def _d_mat(arm: str, ctx: str) -> np.ndarray:
            return np.array(
                [np.array([r["correct"] for r in sc[f"{ctx}_wf"]], float) - np.array([r["correct"] for r in sc[f"{ctx}_wl"]], float) for sc in arms_data[arm]]
            )

        def _t_mat(arm: str, ctx: str) -> np.ndarray:
            return np.array(
                [np.array([1.0 if r["picked_slot"] == 0 else (-1.0 if r["picked_slot"] == 1 else 0.0) for r in sc[f"ties_{ctx}"]], float) for sc in arms_data[arm]]
            )

        primary = c2_conditional_interaction(
            _d_mat("plus", "X"), _d_mat("plus", "Y"), _d_mat("minus", "X"), _d_mat("minus", "Y"), clusters, n_draws=10_000, seed=23501, global_tost_margin=2.0
        )
        ties_I = c2_conditional_interaction(
            _t_mat("plus", "X"), _t_mat("plus", "Y"), _t_mat("minus", "X"), _t_mat("minus", "Y"), tie_clusters, n_draws=10_000, seed=23502, global_tost_margin=2.0
        )
        res_m: Dict[str, Any] = {
            "conflicts_c2_primary": primary,
            "unseen_ties_c2_primary": ties_I,
            "marker_removed_plus_minus_half": cluster_seed_bootstrap(
                0.5 * (_d_mat("plus", "none") - _d_mat("minus", "none")), clusters, n_draws=10_000, seed=23503, tost_margin=3.0
            ),
        }
        if arms_data["neutral"]:
            res_m["neutral_X_minus_Y_half"] = cluster_seed_bootstrap(0.5 * (_d_mat("neutral", "X") - _d_mat("neutral", "Y")), clusters, n_draws=10_000, seed=23504, tost_margin=3.0)
        if arms_data["rand_null"]:
            res_m["rand_null_X_minus_Y_half"] = cluster_seed_bootstrap(0.5 * (_d_mat("rand_null", "X") - _d_mat("rand_null", "Y")), clusters, n_draws=10_000, seed=23505, tost_margin=3.0)
        by_model[m] = res_m

    card = {
        "experiment": "E2.3b_C2_Pure_Tie_Marginal_Balance_Invisible_Rule",
        "script": "src/exp1306b_c2_pure_ties.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "models": models,
        "seed_vocabs": seed_vocabs,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    digest = save_json(OUT_DIR / "summary.json", card, privacy_check=True, overwrite=True)
    save_json(OUT_DIR / "checked.json", {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()}, privacy_check=True, overwrite=True)
    print(f"[E2.3b report] Wrote summary.json sha256={digest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "check", "report"])
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="plus")
    ap.add_argument("--seed", type=int, default=130611)
    ap.add_argument("--vocab", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "run":
        run_c2b(args.model, args.arm, args.seed, args.vocab)
    elif args.cmd == "check":
        check_c2b(args.model, args.arm, args.seed, args.vocab)
    elif args.cmd == "report":
        report_c2b(["o37", "qwen3"], [(130611, 0), (130612, 1), (130613, 0)])


if __name__ == "__main__":
    main()
