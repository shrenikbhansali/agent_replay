"""Verify GPQA joint invariance with Python 3.10+ and two pinned public files.

Run python3 -B -m rank2.verify_joint STORE.  No network, solver, NumPy or
private witness. Outputs only aggregate diagnostics. All rank, tie and
coverage checks use the archived row universe. See prove() for the argument.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import chain
import json
from math import factorial, floor
import os
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .verify_gpqa import public_panel, pinned, require, MODELS, ROWS, PAIRS
else:
    from verify_gpqa import public_panel, pinned, require, MODELS, ROWS, PAIRS


WIDTH = 32
FLOORS = (*range(203, 215), 241)  # worst to best, preserving fractional parts


def freeze(panel, texts, errors):
    """Freeze both endpoints of every shown edge, repeated texts and error rows."""
    collapse = lambda text: " ".join(text.split())
    keys = [[(collapse(prompt), collapse(answer)) for answer in responses]
            for prompt, responses in texts]
    count = Counter(chain.from_iterable(keys))
    locked, repeated, shown = [], 0, 0
    for i, ((labels, pairs, _), names) in enumerate(zip(panel, keys, strict=True)):
        require(len(labels) == len(names), "text width")
        seen = set(chain.from_iterable(pairs))
        repeats = {j for j, name in enumerate(names) if count[name] > 1}
        shown += len(seen)
        repeated += len(repeats)
        locked.append(frozenset(range(len(names))) if i in errors else seen | repeats)
    return locked, dict(shown_slots=shown, repeated_slots=repeated, error_rows=len(errors),
                        frozen_slots=sum(map(len, locked)))


def archive_locks(store, panel):
    """Read GPQA text providers, including the control, in the verifier's row order."""
    board = json.loads((store / "board.json").read_bytes())["gpqa_best_of_k"]
    files = sorted(x for x in board if x.endswith(".json"))
    scalars = [x for x in files if Path(x).stem != "NaiveVerbosityModel"]
    require(len(scalars) == MODELS, "scalar roster")
    keys = prompts = texts = None
    errors = set()
    providers = missing = 0
    with ZipFile(store / "data.zip") as archive:
        for file in files:
            rows = json.loads(archive.read(file))
            rows.sort(key=lambda r: (r["question_id"], r["model_name"]))
            ids = [(r["question_id"], r["model_name"]) for r in rows]
            if keys is None:
                keys = ids
            require(len(set(ids)) == len(ids) == ROWS and ids == keys, "aligned text keys")
            if any("prompt" in r for r in rows):
                source = [r["prompt"] for r in rows]
                require(all(isinstance(x, str) for x in source), "prompt type")
                require(prompts is None or source == prompts, "prompt disagreement")
                prompts = source
            if any("response_1" in r for r in rows):
                candidate = [(r["prompt"], tuple(r[f"response_{k}"] for k in range(1, WIDTH+1)))
                             for r in rows]
                require(all(isinstance(s, str) for _, row in candidate for s in row), "response type")
                require(texts is None or texts == candidate, "response disagreement")
                texts = candidate
                providers += 1
            if file in scalars:
                m = scalars.index(file)
                for i, (row, (labels, pairs, scores)) in enumerate(zip(rows, panel, strict=True)):
                    require(row["scores"] == labels and row["sampled_conflict_pairs"] == pairs,
                            "panel alignment")
                    for j, scalar in enumerate(scores[m], start=1):
                        raw = row[f"score_{j}"]
                        if raw == "$ERROR$":
                            errors.add(i)
                            missing += 1
                        else:
                            require(scalar == raw, "scalar alignment")
            del rows
    require(providers > 0 and missing == 4, "text and error coverage")
    locked, info = freeze(panel, texts, errors)
    return locked, tuple(k[1] for k in keys), dict(info, text_providers=providers, error_cells=missing)


def best(labels, scores):
    """Exact probability of a pass under uniform maximum tie breaking."""
    high = max(scores)
    top = [g for s, g in zip(scores, labels, strict=True) if s == high]
    return Fraction(sum(top), len(top))


def pack(panel, locked, model, generators=None):
    """Greedily pack actual swaps, separately for each payoff direction.

    Match a unique maximum to a unique minimum of the same grade. Both
    incoming scores must pass strictly beyond the other extreme of their
    destination row. Candidate generation uses only the grade of the top
    block that will remain or be created. replay() independently checks it.
    """
    highs, lows = defaultdict(list), defaultdict(list)
    for i, ((labels, _, scores), frozen) in enumerate(zip(panel, locked, strict=True)):
        x = scores[model]
        low, high = min(x), max(x)
        source = generators[i] if generators is not None else None
        for value, bank in [(high, highs), (low, lows)]:
            if x.count(value) == 1:
                j = x.index(value)
                if j not in frozen:
                    bank[sum(labels), labels[j], source].append((i, j, low, high))

    options = {-1: [], 1: []}
    for key, above in highs.items():
        for i, j, lo, hi in above:
            y, _, scores = panel[i]
            x = scores[model]
            runner = max(v for v in x if v != hi)
            second = {g for v, g in zip(x, y) if v == runner}
            if len(second) != 1:
                continue
            for r, s, small, large in lows[key]:
                if not (small < lo and large < hi):
                    continue
                labels, _, columns = panel[r]
                first = {g for v, g in zip(columns[model], labels) if v == large}
                # The two moved grades cancel. A unit shift requires two
                # pure top blocks of opposite grade in the untouched slots.
                if len(first) == 1 and first != second:
                    gain = int(True in second) - int(True in first)
                    options[gain].append((abs(hi - small), i, j, r, s))

    result = {}
    for sign, moves in options.items():
        used, chosen = set(), []
        for _, i, j, r, s in sorted(moves):
            if i not in used and r not in used:
                chosen.append((i, j, r, s))
                used.update((i, r))
        result[sign] = chosen
    return result


def _verify_row(item, frozen, before, after):
    """Check every pass/fail edge, both tie sides and the entire weak order off-slot.

    At common total mass one and uniform per-grade exposure in each row,
    a moved pass carries mass 1/p and a moved fail carries mass 1/(T-p).
    Exactly its incident edges must have the same signed unit change.
    """
    labels, pairs, _ = item
    width = len(labels)
    points = sum(labels)
    require(0 < points < width, "mixed grades")
    changed = [k for k, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    require(len(changed) == 1, "one changed score")
    k = changed[0]
    require(k not in frozen and all(k not in pair for pair in pairs), "frozen exposure")
    rising = after[k] > before[k]
    for t in range(width):
        if t == k:
            continue
        require((before[k] < before[t] and after[k] > after[t]) if rising else
                (before[k] > before[t] and after[k] < after[t]), "strict endpoints")
    sign = 1 if rising == labels[k] else -1
    good = [t for t in range(width) if labels[t]]
    bad = [t for t in range(width) if not labels[t]]
    for a in good:
        for b in bad:
            swing = sign if k == a or k == b else 0
            left = (after[a] > after[b]) - (before[a] > before[b])
            right = (after[a] >= after[b]) - (before[a] >= before[b])
            require(swing == left == right, "exposure or tie-side change")
    return (points, labels[k], rising, Fraction(sign, points if labels[k] else width-points),
            best(labels, after) - best(labels, before))


def replay(panel, locked, model, moves, sign, generators=None):
    """Apply all swaps simultaneously from the original table and check the claimed law."""
    require(sign in (-1, 1), "unit sign")
    before = [scores[model] for _, _, scores in panel]
    after = [list(s) for s in before]
    used = set()
    for i, j, r, s in moves:
        require(0 <= i < len(panel) and 0 <= r < len(panel) and i != r and
                not used.intersection((i, r)), "row reuse")
        require(0 <= j < len(before[i]) and 0 <= s < len(before[r]), "score index")
        used.update((i, r))
        after[i][j], after[r][s] = before[r][s], before[i][j]
    require(sum(a != b for x, z in zip(before, after) for a, b in zip(x, z)) == 2*len(moves),
            "actual changed coordinates")
    delta = Counter()
    for i, _, r, _ in moves:
        if generators is not None:
            require(generators[i] == generators[r], "different generators")
        p, g, up, u, first = _verify_row(panel[i], locked[i], before[i], after[i])
        q, h, high, v, second = _verify_row(panel[r], locked[r], before[r], after[r])
        require(p == q and g == h and not up and high, "unaligned move")
        require(u + v == 0, "unbalanced exposure")
        require(sorted([first, second]) == sorted([0, sign]), "nonunit pair")
        delta[p] += u
        delta[q] += v
    require(all(x == 0 for x in delta.values()), "pass-count imbalance")

    # Check the empirical score law jointly with pass count, binary label,
    # and optionally generator. This also verifies both global endpoints.
    def calibration(table):
        return Counter((sum(labels), generators[i] if generators is not None else None, g, x)
                       for i, ((labels, _, _), row) in enumerate(zip(panel, table, strict=True))
                       for g, x in zip(labels, row, strict=True))

    require(calibration(before) == calibration(after), "calibration drift")
    return sum(best(item[0], row) for item, row in zip(panel, after, strict=True))


def prove(panel, locked, floors=FLOORS, minimum=26, max_pairs=43, generators=None):
    """Construct every model at every rank, then check all adjacent separations.

    For any permutation select one verified version of each model. Models
    have independent score columns, and every version preserves the same
    displayed table, conditional score law and aggregate balanced reports.
    The least adjacent gap across distinct models certifies all permutations.
    """
    m = len(floors)
    require(len(locked) == len(panel) > 0 and m > 1, "panel size")
    require(all(len(cols) == m for _, _, cols in panel), "column count")
    require(generators is None or len(generators) == len(panel), "generator count")
    require(all(type(v) is int for v in floors) and sorted(set(floors)) == list(floors),
            "increasing floor ladder")
    starts, banks = [], []
    for j in range(m):
        start = sum(best(y, scores[j]) for y, _, scores in panel)
        bank = pack(panel, locked, j, generators)
        for sign in (-1, 1):
            total = replay(panel, locked, j, bank[sign], sign, generators)
            require(total == start + sign*len(bank[sign]), "capacity replay")
        starts.append(start)
        banks.append(bank)
    costs = [[x - floor(z) for x in floors] for z in starts]
    used = max(abs(x) for row in costs for x in row)
    slack = min(len(bank[1 if d > 0 else -1]) - abs(d)
                for bank, row in zip(banks, costs) for d in row)
    info = dict(floors=list(floors), min_gain_pairs=min(len(b[1]) for b in banks),
                min_loss_pairs=min(len(b[-1]) for b in banks), minimum_unused_pairs=slack,
                max_pairs_required=used, max_entries=2*used,
                fractional_parts=dict(Counter(str(v-floor(v)) for v in starts)),
                passed=False)
    if slack < 0 or used > max_pairs:
        return info
    achieved = []
    for j, (base, bank, row) in enumerate(zip(starts, banks, costs, strict=True)):
        placement = []
        for target, d in zip(floors, row, strict=True):
            sign = 1 if d > 0 else -1
            total = replay(panel, locked, j, bank[sign][:abs(d)], sign, generators)
            require(total == base + d and floor(total) == target, "placement replay")
            placement.append(total)
        achieved.append(placement)
    gaps = [min(achieved[j][k+1] - achieved[i][k] for i in range(m) for j in range(m) if i != j)
            for k in range(m-1)]
    require(min(gaps) > 0 and gaps[-1] >= minimum, "strict order or leader gap")
    info.update(passed=True, strict_orders=factorial(m), variants=m*m,
                min_adjacent=str(min(gaps)), min_lead=str(gaps[-1]),
                min_lead_percentage_points=str(100*gaps[-1]/len(panel)))
    return info


def released(panel, target):
    """Validate the released score orientation, tie convention and grader coverage."""
    require(len(panel) == ROWS and len(target) == MODELS, "GPQA shape")
    counts = [0] * MODELS
    for labels, pairs, scores in panel:
        require(len(labels) == WIDTH and all(type(y) is bool for y in labels), "binary grades")
        require(len(scores) == MODELS and all(len(col) == WIDTH for col in scores), "scalar width")
        require(len(pairs) == PAIRS, "number of shown pairs")
        for left, right in pairs:
            require(0 <= left < WIDTH and 0 <= right < WIDTH and labels[left] != labels[right],
                    "valid opposite-grade display")
            for j, col in enumerate(scores):
                winner = left if col[left] > col[right] else right
                counts[j] += labels[winner]
    require(all(abs(Fraction(n, PAIRS * ROWS) - Fraction(x)) < Fraction(1, 10**10)
                for n, x in zip(counts, target, strict=True)), "released board")


def verify(store, within_generator=False):
    panel, target = public_panel(store)
    released(panel, target)
    locked, generators, coverage = archive_locks(store, panel)
    pinned(store)
    result = {"joint": prove(panel, locked)}
    if within_generator:
        result["within_generator"] = prove(panel, locked, (*range(210, 222), 231),
                                           minimum=9, max_pairs=81, generators=generators)
    passed = all(r["passed"] and 100*r["max_entries"] <= ROWS*WIDTH for r in result.values())
    return dict(rows=ROWS, models=MODELS, entries_per_model=ROWS*WIDTH, passed=passed,
                coverage=coverage, **result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, help="directory with pinned board.json and data.zip")
    parser.add_argument("--within-generator", action="store_true", help="also check a smaller-gap ladder")
    args = parser.parse_args()
    result = verify(args.store, args.within_generator)
    if "RANK_PRIVATE" in os.environ:
        result["job"] = os.environ.get("SLURM_JOB_ID", "local")
        path = Path(os.environ["RANK_PRIVATE"]) / "verify_joint.json"
        with path.open("x") as f:
            f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    else:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    require(result["passed"], "insufficient verified swaps")
    print("PASS", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit("Verification failed. " + str(exc)) from None
