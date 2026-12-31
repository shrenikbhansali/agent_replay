"""H7 label sensitivity. Only aggregate results leave memory, on a CPU node."""

from fractions import Fraction as Q
import hashlib
import json
import math
import os
from pathlib import Path
import socket

import numpy as np

from rank2 import regrade
from rank2.regrade import UNKNOWN, require
from rank2.utility import auc, utility

MODELS = ("prm-7b", "sky-8b")
STAGE = "8141592"
RULES = ("dynamic", "same_mixed", "same_counts")


def unit(z, denominator):
    """Probabilities below are display values. Decisions use integers."""
    return float(Q(int(z), int(denominator))) if denominator else None


def first_crossing(total, gains, denominator):
    """Positive margins only. Sorted beneficial changes can be made jointly."""
    erase = reverse = before = after = None
    remaining = total
    for cost, gain in enumerate([0] + sorted((g for g in gains if g > 0), reverse=True)):
        old, remaining = remaining, remaining - gain
        if remaining <= 0 and erase is None:
            erase = cost
            before = str(Q(old, denominator)) if cost else None
            after = str(Q(remaining, denominator))
        if remaining < 0:
            reverse = cost
            break
    return dict(erase=erase, reverse=reverse, margin_before_erase=before,
                margin_at_erase=after)


def coefficients(scores, same):
    """One F32 mass difference and one doubled midrank difference per text."""
    n, t, j = scores.shape
    require(t > 1 and j == 2 and same.shape == (n, t), "pair shape")
    scale = math.lcm(*range(1, t + 1))
    require(scale * t < 2**63, "slot scale exceeds int64")
    best = scores == scores.max(1, keepdims=True)
    weights = best.astype(np.int64) * (scale // best.sum(1, keepdims=True))
    # For each observation, count strictly lower plus weakly lower minus 1.
    a, b = scores[:, :, None, :], scores[:, None, :, :]
    ranks = (b < a).sum(2) + (b <= a).sum(2) - 1
    delta = regrade.collapse(weights[:, :, 0] - weights[:, :, 1], same)
    rank = regrade.collapse(ranks[:, :, 1] - ranks[:, :, 0], same)
    size = regrade.collapse(np.ones((n, t), dtype=np.int64), same)
    require((delta.sum(1) == 0).all() and (rank.sum(1) == 0).all(), "rank mass")
    return scale, weights, size, delta, rank


def full_sensitivity(y, allowed, delta, scale):
    """Exact PRM minus Sky full-slate margin, integrated over top ties."""
    denom = scale * len(y)
    total = sum(int(x) for x in (delta * y).sum(1))
    # Each row contributes at most scale units in either direction.
    gains = delta * (2 * y.astype(np.int64) - 1) * allowed
    drops = np.maximum(gains, 0)
    lower = total - sum(map(int, drops.sum(1)))
    upper = total + sum(map(int, np.maximum(-gains, 0).sum(1)))
    return dict(gap=unit(total, denom), exact_gap=str(Q(total, denom)),
                bounds=[unit(lower, denom), unit(upper, denom)],
                texts=first_crossing(total, map(int, gains.ravel()), denom),
                prompts=first_crossing(total, map(int, drops.sum(1)), denom),
                editable_nonzero_texts=int(np.count_nonzero(gains)),
                editable_prompts=int(np.count_nonzero(np.any(gains != 0, axis=1))),
                opposite_edit_capacity=int(np.count_nonzero(drops)))


def merge(d, key, lo, hi):
    old = d.get(key)
    if old is None:
        d[key] = lo, hi
    else:
        d[key] = min(old[0], lo), max(old[1], hi)


def row_options(y, size, rank, allowed, factors):
    """Exact min/max AUC numerator at each edit cost and final pass count."""
    # A text supplies its entire multiplicity, even if only one label changes.
    initial = sum(y)
    t = len(y)
    dp = {(0, 0): (0, 0)}
    for old, m, v, editable in zip(y, size, rank, allowed, strict=True):
        if not m:
            continue
        new = {}
        for label in ((0, 1) if editable else (old,)):
            extra, count, value = int(label != old), m * label, v * label
            for (cost, p), (a, b) in dp.items():
                merge(new, (cost + extra, p + count), a + value, b + value)
        dp = new
    initial_mixed = 0 < initial < t
    out = {rule: {} for rule in RULES}
    for (e, p), (a, b) in dp.items():
        mixed = 0 < p < t
        if not mixed:
            require(a == b == 0, "pure rank sum")
        lo, hi = a * factors[p], b * factors[p]
        merge(out["dynamic"], (e, mixed), lo, hi)
        if mixed == initial_mixed:
            merge(out["same_mixed"], (e, mixed), lo, hi)
        if p == initial:
            merge(out["same_counts"], (e, mixed), lo, hi)
    return out


def mean_range(rows, scale):
    """Sharp mean extrema over completions with a nonempty mixed population."""
    mandatory, optional = [], []
    undefined = 0
    for row in rows:
        pure = [e for e, mixed in row if not mixed]
        active = [v for (e, mixed), v in row.items() if mixed]
        if not pure:
            undefined = None
        elif undefined is not None:
            undefined += min(pure)
        if active:
            bounds = min(v[0] for v in active), max(v[1] for v in active)
            (optional if pure else mandatory).append(bounds)
    extrema = []
    for side, fn in enumerate((min, max)):
        total = sum(v[side] for v in mandatory)
        candidates = []
        for i, value in enumerate([0] + sorted((v[side] for v in optional), reverse=bool(side))):
            total += value
            n = len(mandatory) + i
            if n:
                candidates.append(Q(total, n * scale))
        extrema.append(fn(candidates) if candidates else None)
    return extrema, [len(mandatory), len(mandatory) + len(optional)], undefined


def auc_crossing(rows, scale, lower):
    """Minimum edits to <=0 and <0. A fully pure panel never counts as a tie."""
    if lower is None or lower > 0:
        return dict(erase=None, reverse=None)
    # Drop row options dominated by a cheaper option with the same mixed status.
    actions = []
    for row in rows:
        moves, best = [], {}
        for (e, flag), (lo, _) in sorted(row.items()):
            if flag not in best or lo < best[flag]:
                moves.append((e, flag, lo))
                best[flag] = lo
        actions.append(moves)
    limit = sum(row[-1][0] for row in actions)
    cap = min(8, limit)
    while True:
        dp = {(0, False): 0}
        for moves in actions:
            new = {}
            for (cost, flag), total in dp.items():
                for e, active, z in moves:
                    if cost + e > cap:
                        break
                    key = cost + e, flag or active
                    value = total + z
                    if key not in new or value < new[key]:
                        new[key] = value
            dp = new
        all_mixed = {e: z for (e, any_mixed), z in dp.items() if any_mixed}
        erase = min((e for e, z in all_mixed.items() if z <= 0), default=None)
        reverse = min((e for e, z in all_mixed.items() if z < 0), default=None)
        if erase is not None and (lower == 0 or reverse is not None):
            before = min((z for e, z in all_mixed.items() if e < erase), default=None)
            return dict(erase=erase, reverse=reverse,
                        sum_before_erase=str(Q(before, scale)) if before is not None else None,
                        sum_at_erase=str(Q(all_mixed[erase], scale)))
        require(cap < limit, "AUC bound and edit frontier disagree")
        cap = min(limit, 2 * cap)


def auc_sensitivity(y, size, rank, allowed):
    """Exact Sky minus PRM, half ties, question-weighted over mixed questions."""
    n, t = y.shape
    scale = math.lcm(*(2*p*(t-p) for p in range(1, t)))
    factors = [scale // (2*p*(t-p)) if 0 < p < t else 0 for p in range(t+1)]
    rules = {key: [] for key in RULES}
    total, mixed = 0, 0
    for row in range(n):
        parts = [v[row].tolist() for v in (y, size, rank, allowed)]
        opts = row_options(*parts, factors)
        active = 0 < sum(parts[0]) < t
        for rule in rules:
            rules[rule].append(opts[rule])
        total += opts["dynamic"][0, active][0]
        mixed += int(active)
    result = dict(mixed=mixed, gap=unit(total, mixed*scale),
                  exact_gap=str(Q(total, mixed*scale)) if mixed else None)
    for rule, rows in rules.items():
        extrema, counts, undefined = mean_range(rows, scale)
        result[rule] = dict(mixed_range=counts, make_undefined=undefined,
                            bounds=[float(x) if x is not None else None for x in extrema],
                            texts=auc_crossing(rows, scale, extrema[0]))
    return result


def analyze(y, scores, same, alt):
    """Return aggregates only. Scores must already follow the text cache policy."""
    n, t = y.shape
    require(y.shape == same.shape == alt.shape and scores.shape == (n, t, 2)
            and n > 0 and np.isfinite(scores).all(), "panel shape")
    require(np.isin(alt, [-1, 0, 1]).all() and np.isin(y, [0, 1]).all(), "grades")
    require(np.all((same >= 0) & (same <= np.arange(t))), "representatives")
    for v in (same, alt, y):
        require(np.array_equal(v, np.take_along_axis(v, same, 1)), "duplicate disagreement")
    require(np.array_equal(scores, np.take_along_axis(scores, same[..., None], 1)),
            "uncached panel")
    scale, mass, size, delta, rank = coefficients(scores, same)
    covered = alt != UNKNOWN
    unique = size != 0
    hybrid = np.where(covered, alt, y).astype(np.uint8)
    top = (mass != 0).any(2)
    full_head = (covered | ~top).all(1)
    ms = (covered | (delta == 0)).all(1)
    known_active = ms & (delta != 0).any(1)
    report = dict(prompts=n, slots=n*t, texts=int(unique.sum()),
                  covered_prompts=int(covered.any(1).sum()),
                  complete_prompts=int(covered.all(1).sum()),
                  covered_slots=int(covered.sum()), covered_texts=int((covered & unique).sum()),
                  changed_slots=int((hybrid != y).sum()),
                  changed_texts=int(((hybrid != y) & unique).sum()),
                  changed_prompts=int((hybrid != y).any(1).sum()),
                  covered_slot_transitions={f"{i}_to_{j}":int(((y == i) & (alt == j)).sum())
                                            for i in (0, 1) for j in (0, 1)},
                  slot_rates=regrade.rates(np.full(y.shape, 1/t), y, alt),
                  top_rates={m: regrade.rates(mass[:, :, i] / scale, y, alt)
                             for i, m in enumerate(MODELS)})
    for tag, subset in [("both_top_sets_covered", full_head),
                        ("contrast_support_covered_nonzero", known_active)]:
        def mean_gap(labels):
            z = sum(map(int, (delta * labels).sum(1)[subset]))
            return unit(z, int(subset.sum()) * scale)
        report[tag] = dict(prompts=int(subset.sum()), released_gap=mean_gap(y),
                           alternate_gap=mean_gap(np.where(covered, alt, 0)))
    report["fully_determined_contrasts"] = int(ms.sum())
    for case, labels, allowed in [("released", y, unique),
                                  ("hybrid", hybrid, unique & ~covered)]:
        f = full_sensitivity(labels, allowed, delta, scale)
        a = auc_sensitivity(labels, size, rank, allowed)
        # Cross-check both baselines against the study implementations.
        prob = utility(labels, scores, t).mean(0)
        aa = auc(labels, scores)
        mixed = np.isfinite(aa).all(1)
        require(int(mixed.sum()) == a["mixed"] and
                abs(prob[0] - prob[1] - f["gap"]) < 1e-12, "metric agreement")
        f["judges"] = dict(zip(MODELS, prob.tolist()))
        if mixed.any():
            means = aa[mixed].mean(0)
            require(abs(means[1] - means[0] - a["gap"]) < 1e-12, "AUC agreement")
            a["judges"] = dict(zip(MODELS, means.tolist()))
        report[case] = dict(editable_texts=int(allowed.sum()),
                            full_prm_minus_sky=f, auc_sky_minus_prm=a)
    return report


def cpu_only():
    job = os.environ.get("SLURM_JOB_ID", "")
    require(__debug__ and job.isdigit() and "login" not in socket.gethostname().lower(),
            "run via rank2/cpu.sh on an allocated node with assertions enabled")
    return job


def matched_items(items, ids, source):
    """Use only authenticated item identifiers, with no fallback by row position."""
    wanted, refs = set(ids), {}
    require(len(wanted) == len(ids), "duplicate ID")
    for record in items:
        key = record["id"]
        if key in wanted:
            require(key not in refs and record["source"] == source and record["kind"] == "math",
                    "reference join")
            refs[key] = record["gold"]
    require(set(refs) == wanted, "reference coverage")
    return [refs[i] for i in ids]


def audit_h7():
    job = cpu_only()
    from rank2 import generator_stage as gs
    from rank2.acquire import sha
    from rank2.generator_lock import TABLES, LOCK
    from rank2.structure import jsonl

    def read(path):
        return json.loads(path.read_text())

    base = read(TABLES)
    require(read(LOCK)["dyadic"] == sha(TABLES) and base["job"] == STAGE
            and base["plan"] == sha(gs.AIMS) and base["code"] == sha(Path(gs.__file__)),
            "stage provenance")
    plan = read(gs.AIMS)
    require(plan["screen"] == sha(gs.SCREEN), "screen provenance")
    directory = gs.BASE / STAGE
    meta = base["panels"]["h7"]["meta"]
    require(meta == read(directory / "h7.json"), "panel metadata")
    joins = gs.BASE / base["crosswalk_job"] / "generator_join.json"
    require(sha(joins) == read(gs.SCREEN)["private_sha256"], "crosswalk provenance")
    expected, roles = gs.ordered(read(joins), "h7")
    ids = read(directory / "h7_private.json")["kept"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    require(ids == expected and len(ids) == len(set(ids)) == 1000
            and digest == meta["id_sha"], "ordered H7 cohort")
    g, source, _ = gs.TASKS["h7"]
    models = plan["targets"]["h7"]["models"]
    require(models == meta["models"] and set(MODELS) <= set(models), "model roster")
    # All source paths pass generator_stage.getfile's SHA-256 checks.
    rows, bad = gs.read(g, ids, models)
    require(not bad and set(rows) == set(ids), "candidate coverage")
    labels, texts, scores, _ = zip(*(rows[i] for i in ids))
    references = matched_items(jsonl(gs.getfile("data/items.jsonl")), ids, source)
    rebuilt = gs.build(labels, scores, texts, models, [roles[i] for i in ids])
    x = gs.panel(directory, "h7")
    require(rebuilt.y.shape == (1000, 32) and rebuilt.fingerprint() == meta["sha256"]
            and rebuilt.cached().fingerprint() == x.fingerprint(),
            "restaged and saved panels disagree")
    regrade.check_alignment(x, labels, texts)
    require(gs.disclose(x, gs.POWERS) == base["panels"]["h7"]["tables"]["all"],
            "dyadic disclosure")
    # The parser sees only the frozen reference and each unmodified response string.
    alt, supported, reasons = regrade.grades(zip(references, texts, strict=True), comma=False)
    require(sum(reasons.values()) == x.y.size, "parser tally")
    pair = x.s[:, :, [x.models.index(m) for m in MODELS]]
    report = analyze(x.y, pair, x.same, alt)
    report.update(format="h7-grade-audit-v1", job=job, source_job=STAGE, models=list(MODELS),
                  parser=regrade.VERSION, comma=False, supported_gold_prompts=int(supported.sum()),
                  parser_reasons=reasons, panel_sha256=meta["sha256"],
                  cached_sha256=x.fingerprint(), dyadic_sha256=sha(TABLES),
                  code_sha256=sha(Path(__file__)), parser_sha256=sha(Path(regrade.__file__)),
                  lock_sha256=sha(LOCK), stage_sha256=base["code"])
    return report


def main():
    job = cpu_only()
    from rank2.acquire import ROOT
    out = Path(os.environ["RANK_PRIVATE"]).resolve()
    require(out == (ROOT / ".bench/rank2" / job).resolve(), "private job directory")
    try:
        report = audit_h7()
        data = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    except Exception as error:
        # Never include input fragments from a decoder, join key, or library error in logs.
        frames = []
        tb = error.__traceback__
        while tb:
            frames.append(f"{Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno}")
            tb = tb.tb_next
        raise RuntimeError(f"H7 verification failed ({type(error).__name__}) {' '.join(frames)}") from None
    with (out / "h7_grades.json").open("x") as handle:
        handle.write(data)
    print("Verified aggregate H7 label analysis", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
