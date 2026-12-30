"""R0 post hoc assignment audit on aggregate counts. No interventions or model fits."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/v4/recognition-2/retained.json"


def audit(all_slots, mutable):
    """Assume every movable row can take any slot and all other rows stay fixed."""
    k, n, m = len(all_slots), sum(all_slots), sum(mutable)
    fixed = [x - y for x, y in zip(all_slots, mutable, strict=True)]
    if k < 2 or n <= 0 or min(fixed) < 0 or min(mutable) < 0:
        raise ValueError("invalid histogram")
    # Fill the least occupied slots first. Among tied slots prefer original mass
    # to minimize moves. Each step has least marginal L1 cost by convexity.
    final = fixed.copy()
    for _ in range(m):
        j = min(range(k), key=lambda i: (final[i], final[i] >= all_slots[i], i))
        final[j] += 1

    def tv(counts):
        return sum(abs(x / n - 1 / k) for x in counts) / 2

    naive = [x + m / k for x in fixed]
    assigned = [a - b for a, b in zip(final, fixed)]
    assert sum(assigned) == m and min(assigned) >= 0
    return dict(
        n=n,
        movable=m,
        observed=all_slots,
        fixed=fixed,
        eligible=mutable,
        original_first=all_slots[0] / n,
        eligible_first=mutable[0] / m if m else None,
        uniform_on_eligible_first=naive[0] / n,
        uniform_on_eligible_expected_counts=naive,
        first_change_pp=100 * (naive[0] - all_slots[0]) / n,
        uniform_feasible_in_expectation=max(fixed) * k <= n,
        combined_counts=final,
        combined_assignment=assigned,
        floor_ceil_feasible=max(final) - min(final) <= 1,
        observed_tv=tv(all_slots),
        tv_of_redraw_mean=tv(naive),
        optimal_integer_tv=tv(final),
        unavoidable_tv=sum(max(0, x / n - 1 / k) for x in fixed),
        rows_to_move=sum(max(0, x - y) for x, y in zip(final, all_slots)),
    )


def main():
    payload = DATA.read_bytes()
    profiles = json.loads(payload)["profiles"]
    exact = profiles["all_exact_rational"]["by_length"]
    movable = profiles["exact_literal_screen"]["by_length"]
    results = {
        k: audit(v["slots"], movable.get(k, {}).get("slots", [0] * int(k)))
        for k, v in exact.items()
    }
    print(
        json.dumps(
            dict(
                data=hashlib.sha256(payload).hexdigest(),
                scope="post hoc conditional count calculation only, before training or semantic validation",
                by_length=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
