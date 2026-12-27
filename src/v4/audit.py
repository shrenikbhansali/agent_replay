"""Survey estimators for evaluating a component swap with a finite reader budget.

Only NumPy is required. Provide Boolean old and new solver grades and incumbent
reader successes in both orders. No new reader outcomes are used by predictors.
Scores are probabilities here, not percentage points.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def binary(arr):
    a = np.asarray(arr)
    if not np.isin(a, [0, 1]).all():
        raise ValueError("Expect binary grades on every item")
    return a.astype(int)


@dataclass(frozen=True)
class Audit:
    """An incumbent deployment. The designated solver appears first, then last."""

    x: np.ndarray
    partner: np.ndarray
    reader: np.ndarray

    def __post_init__(self):
        for key in ("x", "partner", "reader"):
            object.__setattr__(self, key, binary(getattr(self, key)))
        if (
            self.x.ndim != 1
            or self.x.size < 2
            or self.partner.shape != self.x.shape
            or self.reader.shape != (2, self.x.size)
        ):
            raise ValueError("Need matched N, N and 2 x N vectors")

    def table(self):
        """Outcomes indexed by the correctness of the first and second answers.

        For absent states, use the mean of a uniform selector and record no
        support. Combining presentations can induce dependence, not extra items.
        """
        keys = np.stack((2 * self.x + self.partner, 2 * self.partner + self.x))
        n = np.bincount(keys.ravel(), minlength=4)
        hits = np.bincount(keys.ravel(), self.reader.ravel(), minlength=4)
        fallback = np.array([0.0, 0.5, 0.5, 1.0])
        return np.divide(hits, n, out=fallback, where=n > 0), n

    def predict(self, z, feasible=None):
        z = binary(z)
        if z.shape != self.x.shape:
            raise ValueError("Replacement is not aligned")
        valid = np.ones_like(z) if feasible is None else binary(feasible)
        if valid.shape != z.shape or (z > valid).any():
            raise ValueError("Feasibility must include all correct predictions")
        table, _ = self.table()
        y = self.partner
        key = lambda a: np.stack([2 * a + y, 2 * y + a])
        old, proposed = table[key(self.x)], table[key(z)]
        symmetric = table.copy()
        symmetric[1:3] = table[1:3].mean()
        bias = table[2] - table[1]
        select = 0.5 + np.array([[0.5], [-0.5]]) * bias
        same = self.x == z
        both = lambda values: np.broadcast_to(values, (2, z.size)).astype(float)
        return dict(
            stable=np.where(same, self.reader, proposed),
            cells=proposed,
            shifted=self.reader + proposed - old,
            unordered=symmetric[key(z)],
            preference=select * z + (1 - select) * y,
            mean=both((z + y) / 2),
            feasible=both(np.where(valid, z, y)),
            ceiling=both(np.maximum(z, y)),
            solo=both(z),
            paired=self.reader.astype(float),
            direct=both(0),
        )

    def forecast(self, z):
        """Analytic gain per slot under a frozen order-conditional table."""
        z = binary(z)
        if z.shape != self.x.shape:
            raise ValueError("Replacement is not aligned")
        a, b, c, d = self.table()[0]
        delta = (z - self.x).mean()
        change = (z != self.partner).mean() - (self.x != self.partner).mean()
        common = 0.5 * ((d - a) * delta + (b + c - a - d) * change)
        signed = 0.5 * (c - b) * delta
        return np.array([common + signed, common - signed])


def estimate(prediction, sample, observed):
    """Estimate a finite-population mean from a simple random sample.

    Return the difference estimate and its usual estimated standard error.
    This function does not choose the sample. Require one uniform sample,
    shared across slots, drawn independently of the reader's answers.
    """
    v = np.asarray(prediction, dtype=float)
    idx = np.asarray(sample)
    y = binary(observed)
    if v.ndim < 1 or idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("Expect an index vector for the sampled requests")
    m = len(idx)
    n = v.shape[-1]
    if not (2 <= m <= n and np.all((idx >= 0) & (idx < n)) and len(np.unique(idx)) == m):
        raise ValueError("Invalid without-replacement sample")
    if v.shape[:-1] + (m,) != y.shape or not np.isfinite(v).all():
        raise ValueError("Mismatched observations")
    errors = y - v[..., idx]
    mean = v.mean(-1) + errors.mean(-1)
    se = np.sqrt((1.0 - m / n) * errors.var(-1, ddof=1) / m)
    return mean, se


def fixed_choices(x, y, z, before, after):
    """Exact accounting for a pure selector, given chosen source identities.

    before and after are zero/one indicators of choosing the designated solver,
    not displayed indices. Supports any leading dimensions, e.g. both orders.
    The first summand is available before rescoring the new reader. The second
    summand is a diagnostic, never used for pre-deployment prediction.
    """
    x, y, z, before, after = map(binary, (x, y, z, before, after))
    retained = before * (z - x)
    switches = (after - before) * (z - y)
    actual = np.where(after, z, y) - np.where(before, x, y)
    np.testing.assert_array_equal(retained + switches, actual)
    return retained, switches


def worst_regret(left, right):
    """Two actions and two indistinguishable cases with nonnegative opposite gaps."""
    if min(left, right) < 0:
        raise ValueError("Expected nonnegative gaps")
    return (left * right) / (left + right) if left + right else 0.0


# Portable CSV interface. No repo-specific imports needed in this file.
COLUMNS = ("service", "id", "old", "new", "partner", "old_first", "old_last")
TRIAL = ("service", "id", "new_first", "new_last")


def _read(path, columns):
    import csv

    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or sorted(reader.fieldnames) != sorted(columns):
            raise ValueError("Expected exactly these columns: " + ", ".join(columns))
        indices = set()
        rows = {}
        for i, row in enumerate(reader, 2):
            if None in row or any(not v or v.strip() != v for v in row.values()):
                raise ValueError(f"Missing or malformed field on line {i}")
            group = row["service"]
            uid = row["id"]
            if any(v[0] in "=+-@\t\n\r" or not v.isprintable() for v in (group, uid)):
                raise ValueError(f"Unsafe spreadsheet label on line {i}")
            if (group, uid) in indices:
                raise ValueError(f"Duplicate key on line {i}")
            indices.add((group, uid))
            grades = [row[k] for k in columns[2:]]
            if not set(grades).issubset({"0", "1"}):
                raise ValueError(f"All grades must be zero or one on line {i}")
            rows.setdefault(group, {})[uid] = [int(v) for v in grades]
    if not rows:
        raise ValueError("Empty audit input")
    return rows


def _sample(name, ids, budget, seed):
    import hashlib
    import json

    if not 2 <= budget <= len(ids):
        raise ValueError("Require at least two requests per service and no more than the population")

    def priority(i):
        key = json.dumps([name, ids[i], seed], ensure_ascii=False, separators=(",", ":")).encode()
        return hashlib.sha256(key).digest()

    return np.array(sorted(range(len(ids)), key=priority)[:budget])


def _interval(entry, se):
    return dict(gain_pp=(100 * entry).tolist(), se_pp=(100 * se).tolist())


def readout(bank, *, budget=None, seed=0, observed=None):
    """Each service is evaluated independently. Equal service weight for allocation."""
    import json
    import hashlib

    output = {"services": {}, "slots": ["incumbent first", "incumbent last"]}
    if observed is not None and (budget is None or set(bank) != set(observed)):
        raise ValueError("Trial must cover the exact sampled services")
    if not bank:
        raise ValueError("At least one service is required")
    chosen = []
    overall = []
    pooled = []
    for name, raw in sorted(bank.items()):
        ids = sorted(raw)
        x, z, y, rf, rl = np.asarray([raw[u] for u in ids], int).T
        model = Audit(x, y, np.stack((rf, rl)))
        pooled.append(model)
        pred = model.predict(z)["stable"]
        cells, n = model.table()
        point = model.forecast(z)
        overall.append(point)
        service = dict(
            n=len(ids),
            old_accuracy_pct=(100 * model.reader.mean(1)).tolist(),
            solo_gain_pp=float(100 * (z - x).mean()),
            cell_rates=cells.tolist(),
            cell_presentations=n.tolist(),
            conditioned_gain_pp=(100 * point).tolist(),
            warnings=[],
        )
        if n.min() == 0:
            service["warnings"].append(
                "A correctness cell has no support. Its rate uses uniform selection."
            )
        if 0 < n.min() < 20 or (n == 0).any():
            service["warnings"].append("Few supporting observations. Use a direct trial.")
        if budget is not None:
            ix = _sample(name, ids, budget, seed)
            keys = [ids[i] for i in ix]
            chosen.extend((name, u) for u in keys)
            if observed is not None:
                if set(observed[name]) != set(keys):
                    raise ValueError("Trial rows do not exactly match the public sample rule")
                labels = np.asarray([observed[name][u] for u in keys], int).T
                trial = {}
                for title, surrogate in [("adjusted", pred), ("paired", model.reader)]:
                    est, se = estimate(surrogate, ix, labels)
                    trial[title] = _interval(est - model.reader.mean(1), se)
                    if (se == 0).any() and len(ix) < len(ids):
                        service["warnings"].append(
                            f"{title} has a zero sample variance. Unseen errors are possible."
                        )
                service["trial"] = trial
        output["services"][name] = service
    # A pooled contrast is request weighted. Under unequal service sizes it
    # must not be substituted for the equal-weight budget contrast below.
    old = Audit(
        np.concatenate([x.x for x in pooled]),
        np.concatenate([x.partner for x in pooled]),
        np.concatenate([x.reader for x in pooled], axis=1),
    )
    pooled_table, pooled_size = old.table()
    output["pooled_counts"] = pooled_size.tolist()
    output["pooled_rates"] = pooled_table.tolist()
    for name, d in output["services"].items():
        x, z, y, *_ = np.asarray(list(bank[name].values()), int).T
        k = lambda t: np.stack([2 * t + y, 2 * y + t])
        d["pooled_gain_pp"] = (100 * (pooled_table[k(z)] - pooled_table[k(x)]).mean(1)).tolist()
    if len(overall) == 2:
        a, b = output["services"]
        contrasts = {}
        for field in ("conditioned_gain_pp", "pooled_gain_pp"):
            contrasts[field] = (
                (np.array(output["services"][a][field]) - output["services"][b][field]) / 2
            ).tolist()
        if observed is not None:
            for method in ("adjusted", "paired"):
                da, db = (output["services"][u]["trial"][method] for u in (a, b))
                contrasts[method] = dict(
                    gain_pp=((np.array(da["gain_pp"]) - db["gain_pp"]) / 2).tolist(),
                    se_pp=(np.hypot(da["se_pp"], db["se_pp"]) / 2).tolist(),
                )
        output["allocation"] = {
            "positive_favors": a,
            "negative_favors": b,
            "weights": [0.5, 0.5],
            "contrasts": contrasts,
        }
    digest = lambda obj: hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    output["population_sha256"] = digest(bank)
    if chosen:
        output["sampling"] = dict(m_per_service=budget, seed=seed, selection_sha256=digest(chosen))
    return output, chosen


def _cli():
    import json
    import csv
    import argparse

    p = argparse.ArgumentParser(
        description="Estimate solver upgrade gains using per-service diagnostics and paired trials."
    )
    p.add_argument("bank", help="CSV of old-reader and both solver grades")
    p.add_argument("--sample", type=int, help="Questions per service in a uniform paired reader trial")
    p.add_argument("--seed", type=int, default=0)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--template", help="Write a new CSV for evaluating sampled questions")
    mode.add_argument("--observed", help="Read the populated trial CSV")
    args = p.parse_args()
    if (args.template or args.observed) and args.sample is None:
        p.error("Set --sample to plan or read a trial")
    try:
        bank = _read(args.bank, COLUMNS)
        obs = _read(args.observed, TRIAL) if args.observed else None
        record, keys = readout(bank, budget=args.sample, seed=args.seed, observed=obs)
        if args.template:
            with open(args.template, "x", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(TRIAL)
                w.writerows([*key, "", ""] for key in keys)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    _cli()
