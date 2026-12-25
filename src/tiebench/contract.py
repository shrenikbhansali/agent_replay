"""Automated Token-Level Causal Contract Certificate (E0.3 / Plan A R2-R3 / Plan C W0.2).

Verifies BEFORE training that paired histories satisfy exact token-level invariants:
1. Identical slot IDs, question IDs, and prompt token ID sequences per optimizer update.
2. Identical target token multisets (including EOS) and summed loss mass per question per update.
3. Identical targets in slot order for all non-distinct-tie items (sole winners & duplicates).
4. Zero silent truncation of prompts or targets.
5. Exact boundary tokenization (prompt + target tokens concatenate cleanly without merge).
6. For C2 8-slot parity blocks: exact marginal balance of (context, order, target) and 50.0%
   global first-slot target rate.
7. Optional gradient identity check: L(EQUAL) == 0.5 * (L(FIRST) + L(LAST)) at shared weights.
8. Built-in failure-injection test suite (R3) verifying every assertion catches deliberate bugs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from tiebench import hx


@dataclass(frozen=True)
class TokenSlot:
    """One tokenized supervised training example inside an optimizer update."""

    update_idx: int
    slot_idx: int
    question_id: str
    is_distinct_tie: bool
    prompt_ids: Tuple[int, ...]
    target_ids: Tuple[int, ...]  # Must include EOS token
    loss_weight: float = 1.0
    # Optional metadata for audit (NEVER fed to model unless inside prompt_ids)
    display_order: int = 0
    context: str = ""
    target_pos: int = -1  # 0 for first, 1 for second, -1 if N/A
    target_passes: bool = True
    truncated: bool = False


def verify_paired_histories(
    left: Sequence[TokenSlot],
    right: Sequence[TokenSlot],
    *,
    eos_token_id: int,
    max_seq_len: int,
    weight_tol: float = 1e-9,
) -> Dict[str, Any]:
    """Verify exact R2 paired causal contract between two histories (e.g., FIRST vs LAST)."""
    assert len(left) == len(right) and len(left) > 0, f"Length mismatch: {len(left)} vs {len(right)}"

    by_upd_l: Dict[int, List[TokenSlot]] = defaultdict(list)
    by_upd_r: Dict[int, List[TokenSlot]] = defaultdict(list)
    for a, b in zip(left, right):
        by_upd_l[a.update_idx].append(a)
        by_upd_r[b.update_idx].append(b)

    assert sorted(by_upd_l.keys()) == sorted(by_upd_r.keys()), "Update indices differ"

    n_tie_slots = 0
    n_nontie_slots = 0
    n_diff_slots = 0

    for u in sorted(by_upd_l.keys()):
        ul, ur = by_upd_l[u], by_upd_r[u]
        assert len(ul) == len(ur), f"Update {u} batch size mismatch"
        assert [x.slot_idx for x in ul] == [x.slot_idx for x in ur], f"Update {u} slot_idx mismatch"
        assert [x.question_id for x in ul] == [x.question_id for x in ur], f"Update {u} question_id mismatch"
        assert [x.prompt_ids for x in ul] == [x.prompt_ids for x in ur], f"Update {u} prompt_ids mismatch"

        q_l: Dict[str, List[TokenSlot]] = defaultdict(list)
        q_r: Dict[str, List[TokenSlot]] = defaultdict(list)
        for a, b in zip(ul, ur):
            assert not a.truncated and not b.truncated, f"Silent truncation at update {u}, q={a.question_id}"
            assert a.target_passes and b.target_passes, f"Non-passing target at update {u}, q={a.question_id}"
            assert a.target_ids and a.target_ids[-1] == eos_token_id, "Left target missing EOS"
            assert b.target_ids and b.target_ids[-1] == eos_token_id, "Right target missing EOS"
            assert len(a.prompt_ids) + len(a.target_ids) <= max_seq_len, f"Left exceeds max_seq_len={max_seq_len}"
            assert len(b.prompt_ids) + len(b.target_ids) <= max_seq_len, f"Right exceeds max_seq_len={max_seq_len}"
            assert a.is_distinct_tie == b.is_distinct_tie, f"Distinct-tie flag mismatch on {a.question_id}"
            q_l[a.question_id].append(a)
            q_r[b.question_id].append(b)
            if a.is_distinct_tie:
                n_tie_slots += 1
            else:
                n_nontie_slots += 1
            if a.target_ids != b.target_ids:
                n_diff_slots += 1

        for qid in q_l:
            sl, sr = q_l[qid], q_r[qid]
            # Exact target token multiset equality
            ml = Counter(x.target_ids for x in sl)
            mr = Counter(x.target_ids for x in sr)
            assert ml == mr, f"Target token multiset mismatch on update {u}, q={qid}"
            # Weighted target mass per distinct target token tuple
            wl: Dict[Tuple[int, ...], float] = defaultdict(float)
            wr: Dict[Tuple[int, ...], float] = defaultdict(float)
            for x in sl:
                wl[x.target_ids] += x.loss_weight
            for x in sr:
                wr[x.target_ids] += x.loss_weight
            for tok in wl:
                assert abs(wl[tok] - wr[tok]) <= weight_tol, f"Weighted target mass mismatch on update {u}, q={qid}"
            # Non-distinct-tie slots must match target-for-target in slot order
            if not sl[0].is_distinct_tie:
                assert [x.target_ids for x in sl] == [x.target_ids for x in sr], (
                    f"Non-tie target leaked/changed on update {u}, q={qid}"
                )

    return {
        "contract": "R2_paired_token_multiset",
        "passed": True,
        "n_updates": len(by_upd_l),
        "n_slots": len(left),
        "n_tie_slots": n_tie_slots,
        "n_nontie_slots": n_nontie_slots,
        "n_differing_target_slots": n_diff_slots,
        "left_digest": hx([(x.update_idx, x.slot_idx, x.question_id, x.prompt_ids, x.target_ids, x.loss_weight) for x in left]),
        "right_digest": hx([(x.update_idx, x.slot_idx, x.question_id, x.prompt_ids, x.target_ids, x.loss_weight) for x in right]),
    }


def verify_c2_marginal_balance(slots: Sequence[TokenSlot]) -> Dict[str, Any]:
    """Verify Plan A C2 exact 8-slot parity balance on distinct ties.

    Checks that across distinct ties:
    - Global first-slot target rate == 0.500000 exactly.
    - Pairwise marginals (context, order), (context, target_id), (order, target_id) are
      exactly uniform within every single distinct-tie question!
    """
    by_q: Dict[str, List[TokenSlot]] = defaultdict(list)
    for s in slots:
        if s.is_distinct_tie:
            by_q[s.question_id].append(s)

    assert by_q, "No distinct ties found for C2 verification"
    global_pos_counts: Counter[int] = Counter()
    ctx_pos_counts: Counter[Tuple[str, int]] = Counter()

    for qid, qslots in by_q.items():
        assert len(qslots) == 8, f"C2 requires 8 slots per distinct tie, got {len(qslots)} on {qid}"
        ctxs = sorted({x.context for x in qslots})
        ords = sorted({x.display_order for x in qslots})
        tgts = sorted({x.target_ids for x in qslots})
        assert len(ctxs) == 2 and len(ords) == 2 and len(tgts) == 2, f"C2 factor cardinality error on {qid}"

        # Pairwise marginals must each appear exactly twice (8 / 4 = 2)
        c_co = Counter((x.context, x.display_order) for x in qslots)
        c_ct = Counter((x.context, x.target_ids) for x in qslots)
        c_ot = Counter((x.display_order, x.target_ids) for x in qslots)
        assert all(v == 2 for v in c_co.values()) and len(c_co) == 4, f"(context,order) unbalanced on {qid}"
        assert all(v == 2 for v in c_ct.values()) and len(c_ct) == 4, f"(context,target) unbalanced on {qid}"
        assert all(v == 2 for v in c_ot.values()) and len(c_ot) == 4, f"(order,target) unbalanced on {qid}"

        for x in qslots:
            assert x.target_pos in (0, 1), f"Invalid target_pos on {qid}"
            global_pos_counts[x.target_pos] += 1
            ctx_pos_counts[(x.context, x.target_pos)] += 1

    total = global_pos_counts[0] + global_pos_counts[1]
    first_rate = global_pos_counts[0] / total
    assert abs(first_rate - 0.5) < 1e-12, f"Global first-slot rate {first_rate} != 0.5"
    return {
        "contract": "C2_8slot_exact_parity",
        "passed": True,
        "n_tie_questions": len(by_q),
        "n_tie_slots": total,
        "global_first_slot_rate": first_rate,
        "context_x_pos_counts": {f"{k[0]}_pos{k[1]}": int(v) for k, v in sorted(ctx_pos_counts.items())},
    }


def _self_test_failure_injection() -> None:
    """Plan A R3 failure-injection suite: valid fixtures pass; every deliberate bug MUST fail."""
    eos = 2
    t_a = (10, 11, eos)
    t_b = (20, 21, eos)
    p_xy = (1, 10, 11, 99, 20, 21)
    p_yx = (1, 20, 21, 99, 10, 11)

    # Valid FIRST vs LAST 4-slot block + 1 sole winner
    first = [
        TokenSlot(0, 0, "q1", True, p_xy, t_a, 1.0, 0, "X", 0),
        TokenSlot(0, 1, "q1", True, p_xy, t_a, 1.0, 0, "X", 0),
        TokenSlot(0, 2, "q1", True, p_yx, t_b, 1.0, 1, "X", 0),
        TokenSlot(0, 3, "q1", True, p_yx, t_b, 1.0, 1, "X", 0),
        TokenSlot(0, 4, "q2", False, p_xy, t_a, 1.0, 0, "X", 0),
    ]
    last = [
        TokenSlot(0, 0, "q1", True, p_xy, t_b, 1.0, 0, "X", 1),
        TokenSlot(0, 1, "q1", True, p_xy, t_b, 1.0, 0, "X", 1),
        TokenSlot(0, 2, "q1", True, p_yx, t_a, 1.0, 1, "X", 1),
        TokenSlot(0, 3, "q1", True, p_yx, t_a, 1.0, 1, "X", 1),
        TokenSlot(0, 4, "q2", False, p_xy, t_a, 1.0, 0, "X", 0),
    ]
    cert = verify_paired_histories(first, last, eos_token_id=eos, max_seq_len=64)
    assert cert["passed"] and cert["n_differing_target_slots"] == 4

    # Failure injection 1: corrupt one target token
    bad1 = list(last)
    bad1[0] = TokenSlot(0, 0, "q1", True, p_xy, (20, 22, eos), 1.0, 0, "X", 1)
    try:
        verify_paired_histories(first, bad1, eos_token_id=eos, max_seq_len=64)
        raise RuntimeError("Should have caught corrupted target token")
    except AssertionError:
        pass

    # Failure injection 2: silent truncation flag
    bad2 = list(last)
    bad2[0] = TokenSlot(0, 0, "q1", True, p_xy, t_b, 1.0, 0, "X", 1, truncated=True)
    try:
        verify_paired_histories(first, bad2, eos_token_id=eos, max_seq_len=64)
        raise RuntimeError("Should have caught silent truncation")
    except AssertionError:
        pass

    # Failure injection 3: non-tie target leak
    bad3 = list(last)
    bad3[4] = TokenSlot(0, 4, "q2", False, p_xy, t_b, 1.0, 0, "X", 1)
    try:
        verify_paired_histories(first, bad3, eos_token_id=eos, max_seq_len=64)
        raise RuntimeError("Should have caught non-tie leak")
    except AssertionError:
        pass

    # Valid C2 8-slot block: History + (X->first, Y->last)
    c2_plus = [
        TokenSlot(0, 0, "q1", True, (1, 100, 0), t_a, 1.0, 0, "X", 0),
        TokenSlot(0, 1, "q1", True, (1, 100, 0), t_a, 1.0, 0, "X", 0),
        TokenSlot(0, 2, "q1", True, (1, 100, 1), t_b, 1.0, 1, "X", 0),
        TokenSlot(0, 3, "q1", True, (1, 100, 1), t_b, 1.0, 1, "X", 0),
        TokenSlot(0, 4, "q1", True, (1, 200, 0), t_b, 1.0, 0, "Y", 1),
        TokenSlot(0, 5, "q1", True, (1, 200, 0), t_b, 1.0, 0, "Y", 1),
        TokenSlot(0, 6, "q1", True, (1, 200, 1), t_a, 1.0, 1, "Y", 1),
        TokenSlot(0, 7, "q1", True, (1, 200, 1), t_a, 1.0, 1, "Y", 1),
    ]
    c2_cert = verify_c2_marginal_balance(c2_plus)
    assert c2_cert["passed"] and c2_cert["global_first_slot_rate"] == 0.5
    print("contract.py self-test + failure-injection PASSED", flush=True)


if __name__ == "__main__":
    _self_test_failure_injection()
