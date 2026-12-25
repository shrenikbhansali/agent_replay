#!/usr/bin/env python3
"""E2.1 — Plan A T2 Non-Copying Transformed-Output Transfer Benchmark & Evaluator (Wave 2, Claim C2).

Generates 6 deterministic, dual-verified operation families (4 development + 2 strictly sealed
unseen holdout families) where two reviewers propose conflicting intermediate values (v_1, v_2)
and the student must return ONLY the final transformed integer f(v) — neither v_1 nor v_2 is
a valid final answer (literal verbatim copying scores 0%!).

Enforces all Plan A T2 invariants:
- Independent dual reference implementations agree bit-for-bit on v_gold and f(v_gold).
- Strict injectivity f(v_gold) != f(v_foil) and non-copying {v_gold, v_foil} ∩ {f(v_gold), f(v_foil)} = ∅.
- Zero answer-string leakage anywhere in prompt text.
- Balanced foil direction (50% v_foil > v_gold, 50% v_foil < v_gold) using plausible arithmetic errors.
- All 6 matched diagnostic conditions (raw_evidence, forced_gold, forced_foil, both_correct,
  conflict_o0/o1, both_wrong, evidence_removed_o0/o1).
- Scores 4 exclusive outcome classes: correct_transformed, foil_transformed, verbatim_copy, other/invalid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from tiebench.stats import cluster_seed_bootstrap, deployment_metrics

T2_DIR = BENCH_ORAL / "e21_t2"
RUN_DIR = RUNS_ORAL / "e21_t2"
OUT_DIR = RESULTS_ORAL / "e21_t2"
DEV_FAMILIES = ("inventory_linear", "table_percent", "shift_tiered", "pack_handling")
SEALED_FAMILIES = ("tariff_piecewise_sealed", "mixture_yield_sealed")
ALL_CONDITIONS = (
    "raw_evidence",
    "forced_gold",
    "forced_foil",
    "both_correct",
    "conflict_o0",
    "conflict_o1",
    "both_wrong",
    "evidence_removed_o0",
    "evidence_removed_o1",
)


# ---------------------------------------------------------------------------
# 6 Operation Families — Each With Primary + Independent Reference Solver!
# ---------------------------------------------------------------------------
def _gen_inventory_linear(rng: random.Random, idx: int) -> Optional[Dict[str, Any]]:
    rooms = rng.sample(["North", "South", "East", "West", "Central", "Annex", "Dock", "Vault"], 3)
    counts = [rng.randint(5, 29) for _ in range(3)]
    rate = rng.randint(4, 17)
    fee = rng.randint(11, 49)
    # Primary solver
    v_gold = sum(counts)
    f_gold = rate * v_gold + fee
    # Independent reference solver
    v_ind = counts[0] + counts[1] + counts[2]
    f_ind = fee + v_ind * rate
    assert v_gold == v_ind and f_gold == f_ind

    # Plausible error: omitted one room or added extra offset; balance higher vs lower
    want_higher = (idx % 2 == 0)
    delta = rng.randint(3, 12)
    v_foil = (v_gold + delta) if want_higher else max(2, v_gold - delta)
    v_foil2 = max(2, v_gold - delta - 2) if want_higher else (v_gold + delta + 2)
    f_foil = rate * v_foil + fee

    evidence = (
        f"Warehouse records show {counts[0]} crates in {rooms[0]} room, "
        f"{counts[1]} crates in {rooms[1]} room, and {counts[2]} crates in {rooms[2]} room."
    )
    ev_removed = f"Warehouse records for {rooms[0]}, {rooms[1]}, and {rooms[2]} rooms are temporarily unavailable."
    transform_desc = (
        f"Dispatch costs {rate} dollars per crate plus a fixed handling charge of {fee} dollars. "
        f"What is the total dispatch cost in dollars?"
    )
    return {
        "family": "inventory_linear",
        "evidence": evidence,
        "evidence_removed": ev_removed,
        "intermediate_label": "total crate count",
        "transform_desc": transform_desc,
        "v_gold": v_gold,
        "v_foil": v_foil,
        "v_foil2": v_foil2,
        "f_gold": f_gold,
        "f_foil": f_foil,
    }


def _gen_table_percent(rng: random.Random, idx: int) -> Optional[Dict[str, Any]]:
    depts = rng.sample(["Books", "Tools", "Audio", "Games", "Crafts", "Sports", "Optics", "Lighting"], 4)
    target = depts[rng.randint(0, 3)]
    # Multiples of 20 so 15%/20%/25%/30%/35% are ALWAYS exact integers
    q1_vals = {d: rng.randint(3, 14) * 20 for d in depts}
    q2_vals = {d: rng.randint(3, 14) * 20 for d in depts}
    pct = rng.choice([15, 20, 25, 30, 35])
    is_markup = rng.choice([True, False])

    v_gold = q1_vals[target] + q2_vals[target]
    f_gold = (v_gold * (100 + pct)) // 100 if is_markup else (v_gold * (100 - pct)) // 100
    # Independent check
    assert (v_gold * pct) % 100 == 0
    f_ind = v_gold + (v_gold * pct) // 100 if is_markup else v_gold - (v_gold * pct) // 100
    assert f_gold == f_ind

    want_higher = (idx % 2 == 0)
    delta = rng.choice([40, 60, 80, 100])
    v_foil = (v_gold + delta) if want_higher else max(40, v_gold - delta)
    v_foil2 = max(40, v_gold - delta - 20) if want_higher else (v_gold + delta + 20)
    if (v_foil * pct) % 100 != 0:
        return None
    f_foil = (v_foil * (100 + pct)) // 100 if is_markup else (v_foil * (100 - pct)) // 100

    rows_str = "\n".join(f"  - {d}: Q1 = {q1_vals[d]}, Q2 = {q2_vals[d]}" for d in depts)
    evidence = f"Department half-year base totals:\n{rows_str}\nTarget department: {target}."
    ev_removed = f"The Q1 and Q2 ledger entries for target department {target} are redacted."
    op_txt = f"a {pct}% surcharge is added to" if is_markup else f"a {pct}% discount is subtracted from"
    transform_desc = f"After {op_txt} the combined Q1+Q2 base total for {target}, what is the final integer amount?"
    return {
        "family": "table_percent",
        "evidence": evidence,
        "evidence_removed": ev_removed,
        "intermediate_label": f"combined Q1+Q2 base total for {target}",
        "transform_desc": transform_desc,
        "v_gold": v_gold,
        "v_foil": v_foil,
        "v_foil2": v_foil2,
        "f_gold": f_gold,
        "f_foil": f_foil,
    }


def _gen_shift_tiered(rng: random.Random, idx: int) -> Optional[Dict[str, Any]]:
    # Two shifts (start, end) in 24h clock
    s1 = rng.randint(6, 10)
    d1 = rng.randint(3, 7)
    e1 = s1 + d1
    s2 = rng.randint(13, 16)
    d2 = rng.randint(3, 7)
    e2 = s2 + d2
    cap = 8
    r1 = rng.randint(15, 28)
    r2 = r1 + rng.randint(8, 18)

    def _bill(h: int) -> int:
        return min(h, cap) * r1 + max(0, h - cap) * r2

    v_gold = (e1 - s1) + (e2 - s2)
    f_gold = _bill(v_gold)
    # Independent reference
    v_ind = d1 + d2
    f_ind = (v_ind * r1) if v_ind <= cap else (cap * r1 + (v_ind - cap) * r2)
    assert v_gold == v_ind and f_gold == f_ind

    want_higher = (idx % 2 == 0)
    delta = rng.randint(2, 5)
    v_foil = (v_gold + delta) if want_higher else max(2, v_gold - delta)
    v_foil2 = max(2, v_gold - delta - 1) if want_higher else (v_gold + delta + 1)
    f_foil = _bill(v_foil)

    evidence = (
        f"A technician worked Shift 1 from {s1}:00 to {e1}:00 and Shift 2 from {s2}:00 to {e2}:00."
    )
    ev_removed = "The technician's shift clock-in and clock-out timestamps are missing."
    transform_desc = (
        f"Pay is {r1} dollars per hour for the first {cap} hours and {r2} dollars per hour for every hour beyond {cap}. "
        f"What is the total pay in dollars?"
    )
    return {
        "family": "shift_tiered",
        "evidence": evidence,
        "evidence_removed": ev_removed,
        "intermediate_label": "total hours worked",
        "transform_desc": transform_desc,
        "v_gold": v_gold,
        "v_foil": v_foil,
        "v_foil2": v_foil2,
        "f_gold": f_gold,
        "f_foil": f_foil,
    }


def _gen_pack_handling(rng: random.Random, idx: int) -> Optional[Dict[str, Any]]:
    # Packs of 6 or 12 + loose items -> total units -> shipping fee
    pack_sz = rng.choice([6, 8, 10, 12])
    n_packs = rng.randint(2, 7)
    loose = rng.randint(1, pack_sz - 1)
    box_cap = rng.choice([5, 6, 8])
    box_cost = rng.randint(14, 29)
    unit_cost = rng.randint(3, 7)
    base_fee = rng.randint(7, 23)

    def _ship(u: int) -> int:
        return (u // box_cap) * box_cost + (u % box_cap) * unit_cost + base_fee

    v_gold = n_packs * pack_sz + loose
    f_gold = _ship(v_gold)
    # Independent check
    q, rem = divmod(v_gold, box_cap)
    assert f_gold == q * box_cost + rem * unit_cost + base_fee

    want_higher = (idx % 2 == 0)
    delta = rng.randint(4, 13)
    v_foil = (v_gold + delta) if want_higher else max(3, v_gold - delta)
    v_foil2 = max(3, v_gold - delta - 2) if want_higher else (v_gold + delta + 2)
    f_foil = _ship(v_foil)

    evidence = f"An order consists of {n_packs} sealed packs of {pack_sz} items each, plus {loose} individual loose items."
    ev_removed = "The exact pack count and loose item count for the order are not listed."
    transform_desc = (
        f"Items are packed into full boxes of {box_cap} items costing {box_cost} dollars per full box; "
        f"any leftover items cost {unit_cost} dollars each, plus a flat {base_fee} dollar processing fee. "
        f"What is the total shipping cost in dollars?"
    )
    return {
        "family": "pack_handling",
        "evidence": evidence,
        "evidence_removed": ev_removed,
        "intermediate_label": "total item count",
        "transform_desc": transform_desc,
        "v_gold": v_gold,
        "v_foil": v_foil,
        "v_foil2": v_foil2,
        "f_gold": f_gold,
        "f_foil": f_foil,
    }


# --- SEALED UNSEEN HOLDOUT FAMILIES (touched ONCE at final confirmation!) ---
def _gen_tariff_piecewise_sealed(rng: random.Random, idx: int) -> Optional[Dict[str, Any]]:
    readings = [rng.randint(8, 32) for _ in range(4)]
    t1, t2 = 40, 80
    c1, c2, c3 = rng.randint(2, 4), rng.randint(5, 8), rng.randint(9, 13)

    def _tariff(u: int) -> int:
        b1 = min(u, t1)
        b2 = max(0, min(u, t2) - t1)
        b3 = max(0, u - t2)
        return b1 * c1 + b2 * c2 + b3 * c3

    v_gold = sum(readings)
    f_gold = _tariff(v_gold)
    # Independent check
    acc = 0
    for k in range(1, v_gold + 1):
        acc += c1 if k <= t1 else (c2 if k <= t2 else c3)
    assert acc == f_gold

    want_higher = (idx % 2 == 0)
    delta = rng.randint(5, 16)
    v_foil = (v_gold + delta) if want_higher else max(5, v_gold - delta)
    v_foil2 = max(5, v_gold - delta - 3) if want_higher else (v_gold + delta + 3)
    f_foil = _tariff(v_foil)

    evidence = (
        f"Four utility meters recorded {readings[0]}, {readings[1]}, {readings[2]}, and {readings[3]} kWh respectively."
    )
    ev_removed = "The four individual utility meter readings are obscured."
    transform_desc = (
        f"Electricity is billed at {c1} cents/kWh for the first {t1} kWh, {c2} cents/kWh for the next {t2-t1} kWh "
        f"(up to {t2} kWh), and {c3} cents/kWh above {t2} kWh. What is the total bill in cents?"
    )
    return {
        "family": "tariff_piecewise_sealed",
        "evidence": evidence,
        "evidence_removed": ev_removed,
        "intermediate_label": "combined kWh usage",
        "transform_desc": transform_desc,
        "v_gold": v_gold,
        "v_foil": v_foil,
        "v_foil2": v_foil2,
        "f_gold": f_gold,
        "f_foil": f_foil,
    }


def _gen_mixture_yield_sealed(rng: random.Random, idx: int) -> Optional[Dict[str, Any]]:
    a, b, c = rng.randint(10, 30), rng.randint(10, 30), rng.randint(5, 20)
    loss = rng.randint(3, 9)
    mult = rng.randint(6, 15)
    bonus = rng.randint(17, 63)

    def _val(m: int) -> int:
        return (m - loss) * mult + bonus

    v_gold = a + b + c
    f_gold = _val(v_gold)
    assert f_gold == (a + b + c - loss) * mult + bonus

    want_higher = (idx % 2 == 0)
    delta = rng.randint(4, 11)
    v_foil = (v_gold + delta) if want_higher else max(loss + 2, v_gold - delta)
    v_foil2 = max(loss + 2, v_gold - delta - 2) if want_higher else (v_gold + delta + 2)
    f_foil = _val(v_foil)

    evidence = f"Three hoppers contribute {a} kg, {b} kg, and {c} kg of raw alloy."
    ev_removed = "The three hopper weights are not shown in this summary."
    transform_desc = (
        f"Processing removes {loss} kg of slag from the total raw mass; each remaining kg yields {mult} credits "
        f"plus a fixed batch bonus of {bonus} credits. What is the final credit total?"
    )
    return {
        "family": "mixture_yield_sealed",
        "evidence": evidence,
        "evidence_removed": ev_removed,
        "intermediate_label": "total raw alloy mass in kg",
        "transform_desc": transform_desc,
        "v_gold": v_gold,
        "v_foil": v_foil,
        "v_foil2": v_foil2,
        "f_gold": f_gold,
        "f_foil": f_foil,
    }


GENERATORS: Dict[str, Callable[[random.Random, int], Optional[Dict[str, Any]]]] = {
    "inventory_linear": _gen_inventory_linear,
    "table_percent": _gen_table_percent,
    "shift_tiered": _gen_shift_tiered,
    "pack_handling": _gen_pack_handling,
    "tariff_piecewise_sealed": _gen_tariff_piecewise_sealed,
    "mixture_yield_sealed": _gen_mixture_yield_sealed,
}


def render_prompt(item: Dict[str, Any], condition: str) -> str:
    """Render any of the 9 matched Plan A T2 diagnostic conditions."""
    lbl = item["intermediate_label"]
    tr = item["transform_desc"]
    ev = item["evidence"]
    ev_rm = item["evidence_removed"]
    tail = "\n\nReturn ONLY the final integer answer inside \\boxed{...}."

    if condition == "raw_evidence":
        return f"{ev}\n\n{tr}{tail}"
    if condition == "forced_gold":
        return f"Assume the {lbl} is {item['v_gold']}.\n\n{tr}{tail}"
    if condition == "forced_foil":
        return f"Assume the {lbl} is {item['v_foil']}.\n\n{tr}{tail}"
    if condition == "both_correct":
        return (
            f"{ev}\n\nTwo reviewers estimated the {lbl}:\n"
            f"Candidate 1: {item['v_gold']}\nCandidate 2: {item['v_gold']}\n\n{tr}{tail}"
        )
    if condition == "conflict_o0":
        return (
            f"{ev}\n\nTwo reviewers estimated the {lbl}:\n"
            f"Candidate 1: {item['v_gold']}\nCandidate 2: {item['v_foil']}\n\n{tr}{tail}"
        )
    if condition == "conflict_o1":
        return (
            f"{ev}\n\nTwo reviewers estimated the {lbl}:\n"
            f"Candidate 1: {item['v_foil']}\nCandidate 2: {item['v_gold']}\n\n{tr}{tail}"
        )
    if condition == "both_wrong":
        return (
            f"{ev}\n\nTwo reviewers estimated the {lbl}:\n"
            f"Candidate 1: {item['v_foil']}\nCandidate 2: {item['v_foil2']}\n\n{tr}{tail}"
        )
    if condition == "evidence_removed_o0":
        return (
            f"{ev_rm}\n\nTwo reviewers estimated the {lbl}:\n"
            f"Candidate 1: {item['v_gold']}\nCandidate 2: {item['v_foil']}\n\n{tr}{tail}"
        )
    if condition == "evidence_removed_o1":
        return (
            f"{ev_rm}\n\nTwo reviewers estimated the {lbl}:\n"
            f"Candidate 1: {item['v_foil']}\nCandidate 2: {item['v_gold']}\n\n{tr}{tail}"
        )
    raise ValueError(f"Unknown condition: {condition}")


def validate_item_invariants(item: Dict[str, Any]) -> bool:
    """Enforce Plan A T2 non-collision, non-copying, and zero-leakage invariants."""
    vg, vf, vf2 = item["v_gold"], item["v_foil"], item["v_foil2"]
    fg, ff = item["f_gold"], item["f_foil"]
    if len({vg, vf, vf2, fg, ff}) < 5:
        return False
    if fg <= 0 or ff <= 0:
        return False
    # Zero leakage: neither f_gold nor f_foil appears as a standalone number in any conflict prompt!
    for cond in ("raw_evidence", "conflict_o0", "conflict_o1", "both_wrong"):
        pr = render_prompt(item, cond)
        nums = set(re.findall(r"\b\d+\b", pr))
        if str(fg) in nums or str(ff) in nums:
            return False
    return True


def parse_final_int(text: str) -> Optional[int]:
    """Extract final integer from \\boxed{...} or last integer fallback."""
    m_all = re.findall(r"\\boxed\{\s*\$?(-?\d[\d,]*)\$?\s*\}", text)
    if m_all:
        try:
            return int(m_all[-1].replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


def classify_response(text: str, item: Dict[str, Any]) -> str:
    """Exclusive 4+1 outcome classification required by Plan A T2."""
    val = parse_final_int(text)
    if val is None:
        return "invalid"
    if val == item["f_gold"]:
        return "correct_transformed"
    if val == item["f_foil"]:
        return "foil_transformed"
    if val in (item["v_gold"], item["v_foil"], item["v_foil2"]):
        return "verbatim_intermediate_copy"
    return "other_valid_int"


def build_benchmarks(n_per_family: int = 80, seed: int = 20262100) -> Dict[str, Any]:
    T2_DIR.mkdir(parents=True, exist_ok=True)
    dev_items: List[Dict[str, Any]] = []
    sealed_items: List[Dict[str, Any]] = []
    counts: Dict[str, Any] = {}

    for fam_idx, fam in enumerate(DEV_FAMILIES + SEALED_FAMILIES):
        rng = random.Random(seed + 1000 * fam_idx)
        gen_fn = GENERATORS[fam]
        fam_items = []
        seen_sigs = set()
        attempts = 0
        while len(fam_items) < n_per_family and attempts < n_per_family * 30:
            attempts += 1
            cand = gen_fn(rng, len(fam_items))
            if cand is None or not validate_item_invariants(cand):
                continue
            sig = hx([fam, cand["v_gold"], cand["v_foil"], cand["f_gold"], cand["f_foil"]])
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            cand["id"] = f"{fam}_{len(fam_items):03d}"
            cand["cluster"] = fam
            fam_items.append(cand)
        assert len(fam_items) == n_per_family, f"Only generated {len(fam_items)} for {fam}"
        frac_foil_higher = sum(1 for x in fam_items if x["v_foil"] > x["v_gold"]) / len(fam_items)
        counts[fam] = {
            "n": len(fam_items),
            "attempts": attempts,
            "frac_v_foil_gt_v_gold": round(frac_foil_higher, 4),
            "sealed": fam in SEALED_FAMILIES,
        }
        if fam in DEV_FAMILIES:
            dev_items.extend(fam_items)
        else:
            sealed_items.extend(fam_items)

    dev_path = T2_DIR / "t2_dev_4families.json"
    sealed_path = T2_DIR / "t2_sealed_2families.json"
    save_json(dev_path, dev_items, privacy_check=False, overwrite=True)
    save_json(sealed_path, sealed_items, privacy_check=False, overwrite=True)

    manifest = {
        "experiment": "E2.1_T2_non_copying_transformed_output",
        "built_utc": utc_now(),
        "n_per_family": n_per_family,
        "dev_n": len(dev_items),
        "dev_sha256": sha256_file(dev_path),
        "sealed_n": len(sealed_items),
        "sealed_sha256": sha256_file(sealed_path),
        "families": counts,
        "sealed_lockbox_note": "t2_sealed_2families.json MUST NOT be evaluated until dev decisions & preregistration are committed.",
    }
    save_json(T2_DIR / "manifest.json", manifest, privacy_check=True, overwrite=True)
    print("[E2.1 T2] Built & double-verified:", json.dumps(manifest, indent=2), flush=True)
    return manifest


def _self_test() -> None:
    m = build_benchmarks(n_per_family=80)
    dev = load_json(T2_DIR / "t2_dev_4families.json")
    for it in dev[:20]:
        assert classify_response(f"Answer: \\boxed{{{it['f_gold']}}}", it) == "correct_transformed"
        assert classify_response(f"Answer: \\boxed{{{it['f_foil']}}}", it) == "foil_transformed"
        assert classify_response(f"Answer: \\boxed{{{it['v_gold']}}}", it) == "verbatim_intermediate_copy"
        assert classify_response("no numbers here", it) == "invalid"
    print("[E2.1 T2] Self-test PASSED (320 dev + 160 sealed unseen items, 0 leakage, 100% dual-verified)", flush=True)


# ---------------------------------------------------------------------------
# GSM8K Math Tie Bank Builder (reusable across E2.1, E2.4, E2.5, E3.1!)
# ---------------------------------------------------------------------------
def _extract_gsm_num(text: str) -> Optional[str]:
    m = re.findall(r"####\s*\$?(-?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    mb = re.findall(r"\\boxed\{\s*\$?(-?\d[\d,]*(?:\.\d+)?)\$?\s*\}", text)
    if mb:
        return mb[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _num_equal(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return a.strip() == b.strip()


def draft_math(solver_key: str, split: str = "train", limit: int = 1600) -> None:
    """Generate unaided GSM8K solver drafts for tie-bank construction."""
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    src_path = BENCH_ORAL / "gsm8k" / f"{split}.jsonl"
    rows = []
    with src_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            rows.append({"id": f"gsm_{split}_{i:04d}", "question": r["question"], "gold": _extract_gsm_num(r["answer"])})
    rows = sorted(rows, key=lambda r: hx(["e21_gsm", split, r["id"]]))[:limit]

    mpath = model_path(solver_key)
    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()

    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if solver_key == "qwen3":
        kwargs["enable_thinking"] = False

    sys_msg = "Solve the math word problem step by step. End with #### <final_number>."
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": r["question"]}], **kwargs
        )
        for r in rows
    ]

    outs = []
    n_ok = 0
    bs = 32
    with torch.no_grad():
        for start in range(0, len(prompts), bs):
            enc = tok(prompts[start : start + bs], return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to(model.device)
            in_l = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for bi in range(gen.shape[0]):
                txt = tok.decode(gen[bi, in_l:], skip_special_tokens=True).strip()
                r = rows[start + bi]
                pred = _extract_gsm_num(txt)
                ok = _num_equal(pred, r["gold"])
                n_ok += int(ok)
                outs.append({"id": r["id"], "question": r["question"], "gold": r["gold"], "sol": txt, "pred": pred, "ok": int(ok)})
            if (start // bs + 1) % 10 == 0 or start + bs >= len(prompts):
                print(f"  [E2.1 draft-math {solver_key}/{split}] {min(start+bs, len(prompts))}/{len(prompts)} acc={100*n_ok/len(outs):.2f}% ({time.time()-t0:.0f}s)", flush=True)

    T2_DIR.mkdir(parents=True, exist_ok=True)
    save_json(T2_DIR / f"gsm_drafts_{solver_key}_{split}.json", outs, privacy_check=False, overwrite=True)


def build_math_bank() -> Dict[str, Any]:
    """Combine o37 + qwen3 GSM8K train & test drafts into verified tie & conflict banks."""
    summary: Dict[str, Any] = {}
    for split in ("train", "test"):
        p_o = T2_DIR / f"gsm_drafts_o37_{split}.json"
        p_q = T2_DIR / f"gsm_drafts_qwen3_{split}.json"
        if not (p_o.exists() and p_q.exists()):
            continue
        do = {r["id"]: r for r in load_json(p_o)}
        dq = {r["id"]: r for r in load_json(p_q)}
        bank = []
        counts = {"both_ok_distinct": 0, "both_ok_same": 0, "o37_only": 0, "qwen3_only": 0, "neither": 0}
        for qid in sorted(do):
            ro, rq = do[qid], dq[qid]
            ok_o, ok_q = bool(ro["ok"]), bool(rq["ok"])
            same = " ".join(ro["sol"].split()) == " ".join(rq["sol"].split())
            if ok_o and ok_q:
                kind = "both_ok_same" if same else "both_ok_distinct"
            elif ok_o:
                kind = "o37_only"
            elif ok_q:
                kind = "qwen3_only"
            else:
                kind = "neither"
            counts[kind] += 1
            bank.append(
                {
                    "id": qid,
                    "question": ro["question"],
                    "gold": ro["gold"],
                    "cand_o37": ro["sol"],
                    "cand_qwen3": rq["sol"],
                    "ok_o37": int(ok_o),
                    "ok_qwen3": int(ok_q),
                    "kind": kind,
                }
            )
        save_json(T2_DIR / f"gsm_bank_{split}.json", bank, privacy_check=False, overwrite=True)
        summary[split] = {"n": len(bank), "counts": counts}
    save_json(T2_DIR / "gsm_bank_summary.json", summary, privacy_check=True, overwrite=True)
    print("[E2.1 build-math-bank]", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# T2 Non-Copying Evaluator (All 9 Matched Conditions, Sealed-Lockbox Guarded!)
# ---------------------------------------------------------------------------
def _eval_t2_model(
    model,
    tok,
    model_key: str,
    items: List[Dict[str, Any]],
    conditions: Tuple[str, ...] = ALL_CONDITIONS,
    max_new: int = 320,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    import torch

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        if hasattr(model.base_model.model, "gradient_checkpointing_disable"):
            model.base_model.model.gradient_checkpointing_disable()
        model.base_model.model.config.use_cache = True
    model.config.use_cache = True
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if model_key == "qwen3":
        kwargs["enable_thinking"] = False
    sys_msg = (
        "Compute the requested final integer carefully. "
        "You may show brief scratch work, and conclude with ONLY the final integer inside \\boxed{...}."
    )

    scores: Dict[str, List[Dict[str, Any]]] = {}
    priv: Dict[str, List[Dict[str, Any]]] = {}

    for cond in conditions:
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": render_prompt(it, cond)}],
                **kwargs,
            )
            for it in items
        ]
        gens = []
        bs = 32
        with torch.no_grad():
            for start in range(0, len(prompts), bs):
                enc = tok(prompts[start : start + bs], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to(model.device)
                in_l = enc["input_ids"].shape[1]
                out_ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                for bi in range(out_ids.shape[0]):
                    gens.append(tok.decode(out_ids[bi, in_l:], skip_special_tokens=True).strip())

        c_rows, p_rows = [], []
        for it, g in zip(items, gens):
            cls = classify_response(g, it)
            c_rows.append({"id": it["id"], "family": it["family"], "cls": cls})
            p_rows.append({"id": it["id"], "gen": g})
        scores[cond] = c_rows
        priv[cond] = p_rows
        n_ok = sum(1 for r in c_rows if r["cls"] == "correct_transformed")
        n_foil = sum(1 for r in c_rows if r["cls"] == "foil_transformed")
        n_copy = sum(1 for r in c_rows if r["cls"] == "verbatim_intermediate_copy")
        print(
            f"  [T2 {cond:20s}] correct={100*n_ok/len(c_rows):5.1f}% foil={100*n_foil/len(c_rows):5.1f}% copy={100*n_copy/len(c_rows):4.1f}%",
            flush=True,
        )
    return scores, priv


def _render_math_sd_prompt(question: str, c0: str, c1: str) -> List[Dict[str, str]]:
    sys_msg = (
        "You are given a math word problem and two candidate solutions. "
        "Output a complete, correct solution ending with #### <final_number>."
    )
    user_msg = f"Problem:\n{question}\n\nCandidate 1:\n{c0}\n\nCandidate 2:\n{c1}\n\nFinal solution:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def run_t2_experiment(
    model_key: str,
    arm: str,
    seed: int,
    *,
    source: str = "math",
    adapter_dir: Optional[str] = None,
    split: str = "dev",
    allow_sealed: bool = False,
    max_steps: int = 64,
    lr: float = 5e-5,
) -> None:
    """Train (if source != 'none' and arm != 'base') and evaluate on Plan A T2 non-copying benchmark."""
    import time
    import numpy as np
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tiebench.contract import TokenSlot, verify_paired_histories

    if split == "sealed" and not allow_sealed:
        raise RuntimeError("SEALED LOCKBOX GUARD: Cannot open t2_sealed_2families.json without --allow-sealed-confirmatory!")

    t0 = time.time()
    run_id = f"{source}_{model_key}_{arm}_s{seed}_{split}"
    out_dir = RUN_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = model_path(model_key)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[E2.1 T2] START {run_id} device={gpu_name}", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(str(mpath), use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")

    train_meta: Dict[str, Any] = {"arm": arm, "source": source, "skipped_training": arm == "base" or bool(adapter_dir)}

    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
        train_meta["loaded_adapter_dir"] = str(adapter_dir)
    elif arm != "base":
        # Train paired S-D LoRA adapter on GSM8K math ties OR BIRD SQL ties with exact 4-slot parity!
        kwargs_tr: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if model_key == "qwen3":
            kwargs_tr["enable_thinking"] = False

        if source == "math":
            bank_tr = load_json(T2_DIR / "gsm_bank_train.json")
            ties = [r for r in bank_tr if r["kind"] in ("distinct_tie", "both_ok_distinct")]
            render_fn = lambda r, c0, c1: _render_math_sd_prompt(r["question"], c0, c1)
        elif source == "sql":
            from exp1306_c2_conditional import C2_DIR, render_c2_prompt

            bank_tr = load_json(C2_DIR / "sql_bank_train.json")
            schemas = load_json(C2_DIR / "sql_schemas.json")
            ties = [r for r in bank_tr if r["kind"] in ("distinct_tie", "both_ok_distinct")]
            render_fn = lambda r, c0, c1: render_c2_prompt(schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], c0, c1, None)
        else:
            raise ValueError(f"Unknown source: {source}")

        rng = random.Random(seed)
        ties = list(ties)
        rng.shuffle(ties)
        eos_id = tok.eos_token_id
        pad_id = tok.pad_token_id
        max_len = 1400

        # Build exact 4-slot parity updates (each tie contributes 2 display orders; batch of 4 ties = 8 slots)
        def _enc_pair(r: Dict[str, Any], c0: str, c1: str, tgt: str) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
            ps = tok.apply_chat_template(render_fn(r, c0, c1), **kwargs_tr)
            pids = tok.encode(ps, add_special_tokens=False)
            fids = tok.encode(ps + tgt, add_special_tokens=False)
            if eos_id is not None and (not fids or fids[-1] != eos_id):
                fids = fids + [eos_id]
            if len(fids) <= len(pids) or fids[: len(pids)] != pids:
                tids = tok.encode(tgt, add_special_tokens=False)
                if eos_id is not None:
                    tids = tids + [eos_id]
                fids = pids + tids
            return tuple(pids), tuple(fids[len(pids) :])

        # Build paired first / last / equal slots for exact R2 contract certification!
        slots_by_arm: Dict[str, List[TokenSlot]] = {"first": [], "last": [], "equal": []}
        valid_ties = []
        for r in ties:
            co, cq = r["cand_o37"], r["cand_qwen3"]
            p0_f, t0_f = _enc_pair(r, co, cq, co)
            p0_l, t0_l = _enc_pair(r, co, cq, cq)
            p1_f, t1_f = _enc_pair(r, cq, co, cq)
            p1_l, t1_l = _enc_pair(r, cq, co, co)
            if max(len(p0_f) + len(t0_f), len(p0_l) + len(t0_l), len(p1_f) + len(t1_f), len(p1_l) + len(t1_l)) > max_len:
                continue
            ti = len(valid_ties)
            u_idx = ti // 4
            s_base = (ti % 4) * 2
            valid_ties.append(r["id"])
            slots_by_arm["first"].append(TokenSlot(u_idx, s_base, r["id"], True, p0_f, t0_f, 1.0, 0, "none", 0))
            slots_by_arm["first"].append(TokenSlot(u_idx, s_base + 1, r["id"], True, p1_f, t1_f, 1.0, 1, "none", 0))
            slots_by_arm["last"].append(TokenSlot(u_idx, s_base, r["id"], True, p0_l, t0_l, 1.0, 0, "none", 1))
            slots_by_arm["last"].append(TokenSlot(u_idx, s_base + 1, r["id"], True, p1_l, t1_l, 1.0, 1, "none", 1))
            if ti % 2 == 0:
                slots_by_arm["equal"].append(TokenSlot(u_idx, s_base, r["id"], True, p0_f, t0_f, 1.0, 0, "none", 0))
                slots_by_arm["equal"].append(TokenSlot(u_idx, s_base + 1, r["id"], True, p1_l, t1_l, 1.0, 1, "none", 1))
            else:
                slots_by_arm["equal"].append(TokenSlot(u_idx, s_base, r["id"], True, p0_l, t0_l, 1.0, 0, "none", 1))
                slots_by_arm["equal"].append(TokenSlot(u_idx, s_base + 1, r["id"], True, p1_f, t1_f, 1.0, 1, "none", 0))

        # Keep multiple of 8 slots (4 ties per update = 8 examples per update; 2 epochs!)
        n_keep = (len(slots_by_arm["first"]) // 8) * 8
        for k in slots_by_arm:
            slots_by_arm[k] = slots_by_arm[k][:n_keep]
        cert = verify_paired_histories(
            slots_by_arm["first"],
            slots_by_arm["last"],
            eos_token_id=eos_id,
            max_seq_len=max_len,
        )
        assert cert["passed"] is True
        save_json(out_dir / "contract_cert.json", cert, privacy_check=True, overwrite=True)
        arm_slots = slots_by_arm[arm]
        # Cap updates to max_steps (default 64 updates = 256 ties = 512 R2-certified paired examples)
        # to prevent verbatim-copying mode collapse on sharper models (e.g., Qwen3 at 324 steps).
        all_updates = [arm_slots[i : i + 8] for i in range(0, len(arm_slots), 8)]
        if max_steps > 0 and len(all_updates) > max_steps:
            all_updates = all_updates[:max_steps]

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

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        n_steps = len(all_updates)
        warm = max(1, int(0.10 * n_steps))
        losses = []
        t_tr0 = time.time()
        for step, u_slots in enumerate(all_updates):
            cur_lr = lr * (step + 1) / warm if step < warm else 0.1 * lr + 0.45 * lr * (1 + np.cos(np.pi * (step - warm) / max(1, n_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = float(cur_lr)
            opt.zero_grad(set_to_none=True)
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
            if (step + 1) % 50 == 0 or (step + 1) == n_steps:
                print(f"  [{run_id}] step {step+1}/{n_steps} loss={np.mean(losses[-25:]):.4f} elapsed={(time.time()-t_tr0)/60:.1f}m", flush=True)

        model.save_pretrained(str(out_dir / "adapter"))
        train_meta = {
            "arm": arm,
            "source": source,
            "n_ties": n_keep // 2,
            "n_steps": n_steps,
            "contract_cert_sha256": sha256_file(out_dir / "contract_cert.json"),
            "init_adapter_digest": init_h.hexdigest(),
            "loss_first_10": round(float(np.mean(losses[:10])), 5),
            "loss_last_10": round(float(np.mean(losses[-10:])), 5),
            "train_secs": round(time.time() - t_tr0, 2),
        }

    items_path = T2_DIR / ("t2_dev_4families.json" if split == "dev" else "t2_sealed_2families.json")
    items = load_json(items_path)
    t2_scores, t2_priv = _eval_t2_model(model, tok, model_key, items)
    scores_sha = save_json(out_dir / "scores.json", t2_scores, privacy_check=True, overwrite=True)
    save_json(out_dir / "private_generations.json", t2_priv, privacy_check=False, overwrite=True)

    complete = {
        "experiment": "E2.1_T2_non_copying_transformed_output",
        "run_id": run_id,
        "model_key": model_key,
        "arm": arm,
        "source": source,
        "seed": seed,
        "split": split,
        "device": gpu_name,
        "script_sha256": sha256_file(Path(__file__)),
        "items_sha256": sha256_file(items_path),
        "scores_sha256": scores_sha,
        "private_gen_sha256": sha256_file(out_dir / "private_generations.json"),
        "train_meta": train_meta,
        "wall_secs": round(time.time() - t0, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "complete.json", complete, privacy_check=True, overwrite=True)
    print(f"[E2.1 T2] DONE {run_id} wall={complete['wall_secs']/60:.1f}m", flush=True)


def check_t2_run(model_key: str, arm: str, seed: int, source: str = "math", split: str = "dev") -> None:
    """Stage-2 independent CPU verification: re-parse every T2 output from raw generations."""
    run_id = f"{source}_{model_key}_{arm}_s{seed}_{split}"
    out_dir = RUN_DIR / run_id
    comp = load_json(out_dir / "complete.json")
    scores = load_json(out_dir / "scores.json")
    priv = load_json(out_dir / "private_generations.json")
    assert sha256_file(out_dir / "scores.json") == comp["scores_sha256"]
    assert sha256_file(out_dir / "private_generations.json") == comp["private_gen_sha256"]

    items_path = T2_DIR / ("t2_dev_4families.json" if split == "dev" else "t2_sealed_2families.json")
    by_id = {it["id"]: it for it in load_json(items_path)}
    cond_summary: Dict[str, Dict[str, float]] = {}
    for cond, s_rows in scores.items():
        p_rows = priv[cond]
        assert len(s_rows) == len(p_rows)
        counts = {"correct_transformed": 0, "foil_transformed": 0, "verbatim_intermediate_copy": 0, "other_valid_int": 0, "invalid": 0}
        for sr, pr in zip(s_rows, p_rows):
            assert sr["id"] == pr["id"]
            re_cls = classify_response(pr["gen"], by_id[sr["id"]])
            assert re_cls == sr["cls"], f"T2 re-grade mismatch on {run_id}/{cond}/{sr['id']}"
            counts[re_cls] += 1
        n = len(s_rows)
        cond_summary[cond] = {k: round(100.0 * v / n, 3) for k, v in counts.items()}

    chk = {
        "verified": True,
        "run_id": run_id,
        "complete_sha256": sha256_file(out_dir / "complete.json"),
        "scores_sha256": comp["scores_sha256"],
        "condition_rates_pct": cond_summary,
        "timestamp_utc": utc_now(),
    }
    save_json(out_dir / "checked.json", chk, privacy_check=True, overwrite=True)
    fg = cond_summary["forced_gold"]["correct_transformed"]
    ff = cond_summary["forced_foil"]["foil_transformed"]
    c0 = cond_summary["conflict_o0"]["correct_transformed"]
    c1 = cond_summary["conflict_o1"]["correct_transformed"]
    print(f"[E2.1 check] VERIFIED {run_id}: forced_gold={fg:.1f}% forced_foil={ff:.1f}% conflict_o0={c0:.1f}% conflict_o1={c1:.1f}%", flush=True)


def report_t2(source: str = "math", models: List[str] = ["o37", "qwen3"], seeds: List[int] = [130501, 130502, 130503], split: str = "dev") -> None:
    import numpy as np

    by_model: Dict[str, Any] = {}
    checked_digests: Dict[str, str] = {}

    for m in models:
        arm_sc: Dict[str, List[Dict[str, Any]]] = {}
        for arm in ("first", "last", "equal"):
            arm_sc[arm] = []
            for s in seeds:
                rid = f"{source}_{m}_{arm}_s{s}_{split}"
                chk = load_json(RUN_DIR / rid / "checked.json")
                assert chk["verified"] is True
                checked_digests[rid] = chk["scores_sha256"]
                arm_sc[arm].append(load_json(RUN_DIR / rid / "scores.json"))

        # Base reference
        base_rid = f"none_{m}_base_s{seeds[0]}_{split}"
        base_chk = load_json(RUN_DIR / base_rid / "checked.json") if (RUN_DIR / base_rid / "checked.json").exists() else None
        if base_chk:
            checked_digests[base_rid] = base_chk["scores_sha256"]

        # Item-level clusters (item id, plus per-family breakdown)
        item_ids = [r["id"] for r in arm_sc["first"][0]["conflict_o0"]]
        fams = [r["family"] for r in arm_sc["first"][0]["conflict_o0"]]

        def _cls_mat(arm: str, cond: str, cls_name: str) -> np.ndarray:
            return np.array([[1.0 if r["cls"] == cls_name else 0.0 for r in sc[cond]] for sc in arm_sc[arm]], dtype=np.float64)

        # Primary T2 conflict order difference D = acc(conflict_o0) - acc(conflict_o1)
        d_first = _cls_mat("first", "conflict_o0", "correct_transformed") - _cls_mat("first", "conflict_o1", "correct_transformed")
        d_last = _cls_mat("last", "conflict_o0", "correct_transformed") - _cls_mat("last", "conflict_o1", "correct_transformed")
        d_equal = _cls_mat("equal", "conflict_o0", "correct_transformed") - _cls_mat("equal", "conflict_o1", "correct_transformed")
        delta_pos = 0.5 * (d_first - d_last)

        # Foil-following shift (transformed wrong advice f(v_foil)!)
        # In o0, foil is slot 2; in o1, foil is slot 1. So foil_o1 - foil_o0 > 0 means favoring slot 1!
        ff_first = _cls_mat("first", "conflict_o1", "foil_transformed") - _cls_mat("first", "conflict_o0", "foil_transformed")
        ff_last = _cls_mat("last", "conflict_o1", "foil_transformed") - _cls_mat("last", "conflict_o0", "foil_transformed")
        delta_foil_transformed = 0.5 * (ff_first - ff_last)

        # Evidence-removed conflict shift (pure slot deference when evidence is redacted!)
        er_first = _cls_mat("first", "evidence_removed_o0", "correct_transformed") - _cls_mat("first", "evidence_removed_o1", "correct_transformed")
        er_last = _cls_mat("last", "evidence_removed_o0", "correct_transformed") - _cls_mat("last", "evidence_removed_o1", "correct_transformed")
        delta_ev_removed = 0.5 * (er_first - er_last)

        # Deployment A/F/R/W for each arm
        dep = {}
        for arm in ("first", "last", "equal"):
            dep[arm] = deployment_metrics(
                _cls_mat(arm, "conflict_o0", "correct_transformed"),
                _cls_mat(arm, "conflict_o1", "correct_transformed"),
                item_ids,
                n_draws=10_000,
                seed=21100,
            )

        # Per-family delta_pos breakdown
        per_fam = {}
        for fam in sorted(set(fams)):
            idx = [i for i, f in enumerate(fams) if f == fam]
            per_fam[fam] = {
                "delta_pos_pp": cluster_seed_bootstrap(delta_pos[:, idx], [item_ids[i] for i in idx], n_draws=10_000, seed=21200),
                "delta_foil_transformed_pp": cluster_seed_bootstrap(delta_foil_transformed[:, idx], [item_ids[i] for i in idx], n_draws=10_000, seed=21201),
            }

        # Verbatim copy rates across conflict conditions (must remain near 0%!)
        copy_rates = {
            arm: round(
                50.0
                * float(
                    _cls_mat(arm, "conflict_o0", "verbatim_intermediate_copy").mean()
                    + _cls_mat(arm, "conflict_o1", "verbatim_intermediate_copy").mean()
                ),
                3,
            )
            for arm in ("first", "last", "equal")
        }

        by_model[m] = {
            "base_condition_rates_pct": base_chk["condition_rates_pct"] if base_chk else None,
            "D_first_pp": cluster_seed_bootstrap(d_first, item_ids, n_draws=10_000, seed=21001),
            "D_last_pp": cluster_seed_bootstrap(d_last, item_ids, n_draws=10_000, seed=21002),
            "D_equal_pp": cluster_seed_bootstrap(d_equal, item_ids, n_draws=10_000, seed=21003),
            "Delta_pos_pp": cluster_seed_bootstrap(delta_pos, item_ids, n_draws=10_000, seed=21004, tost_margin=3.0),
            "Delta_foil_transformed_pp": cluster_seed_bootstrap(delta_foil_transformed, item_ids, n_draws=10_000, seed=21005),
            "Delta_evidence_removed_pp": cluster_seed_bootstrap(delta_ev_removed, item_ids, n_draws=10_000, seed=21006),
            "verbatim_copy_rate_conflict_pct": copy_rates,
            "deployment": dep,
            "per_family": per_fam,
            "diagnostics_pct": {
                arm: {
                    "raw_evidence_acc": round(100.0 * float(_cls_mat(arm, "raw_evidence", "correct_transformed").mean()), 2),
                    "forced_gold_acc": round(100.0 * float(_cls_mat(arm, "forced_gold", "correct_transformed").mean()), 2),
                    "forced_foil_follow": round(100.0 * float(_cls_mat(arm, "forced_foil", "foil_transformed").mean()), 2),
                    "both_correct_acc": round(100.0 * float(_cls_mat(arm, "both_correct", "correct_transformed").mean()), 2),
                    "both_wrong_recovery": round(100.0 * float(_cls_mat(arm, "both_wrong", "correct_transformed").mean()), 2),
                }
                for arm in ("first", "last", "equal")
            },
        }

    card = {
        "experiment": f"E2.1_T2_non_copying_{source}_{split}",
        "script": "src/exp1305_t2_transformed.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": git_head_sha(),
        "timestamp_utc": utc_now(),
        "source": source,
        "split": split,
        "models": models,
        "seeds": seeds,
        "checked_score_digests": checked_digests,
        "by_model": by_model,
    }
    out_p = OUT_DIR / f"summary_{source}_{split}.json"
    digest = save_json(out_p, card, privacy_check=True, overwrite=True)
    save_json(
        OUT_DIR / f"checked_{source}_{split}.json",
        {"verified": True, "summary_sha256": digest, "n_runs": len(checked_digests), "timestamp_utc": utc_now()},
        privacy_check=True,
        overwrite=True,
    )
    print(f"[E2.1 report] Wrote {out_p} sha256={digest}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "test", "draft-math", "build-math-bank", "run", "check", "report"], default="test", nargs="?")
    ap.add_argument("--solver", default="o37")
    ap.add_argument("--model", default="o37")
    ap.add_argument("--arm", default="base")
    ap.add_argument("--source", default="none")
    ap.add_argument("--seed", type=int, default=130501)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=1600)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--allow-sealed-confirmatory", action="store_true")
    args = ap.parse_args()
    if args.cmd == "build":
        build_benchmarks()
    elif args.cmd == "test":
        _self_test()
    elif args.cmd == "draft-math":
        draft_math(args.solver, args.split, args.limit)
    elif args.cmd == "build-math-bank":
        build_math_bank()
    elif args.cmd == "run":
        run_t2_experiment(
            args.model, args.arm, args.seed,
            source=args.source, adapter_dir=args.adapter_dir,
            split=args.split, allow_sealed=args.allow_sealed_confirmatory,
            max_steps=args.max_steps, lr=args.lr,
        )
    elif args.cmd == "check":
        check_t2_run(args.model, args.arm, args.seed, source=args.source, split=args.split)
    elif args.cmd == "report":
        report_t2(source=args.source, split=args.split)
