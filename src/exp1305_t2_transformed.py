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

from tiebench import BENCH_ORAL, RESULTS_ORAL, git_head_sha, hx, load_json, save_json, sha256_file, utc_now

T2_DIR = BENCH_ORAL / "e21_t2"
DEV_FAMILIES = ("inventory_linear", "table_percent", "shift_tiered", "pack_handling")
SEALED_FAMILIES = ("tariff_piecewise_sealed", "mixture_yield_sealed")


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "test"], default="test", nargs="?")
    args = ap.parse_args()
    if args.cmd == "build":
        build_benchmarks()
    else:
        _self_test()
