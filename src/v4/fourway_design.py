"""Deterministic enrollment, question controls and a metadata-only negative predictor."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import numpy as np

PANELS = ("any", "split", "double")
FILES = ("mean", "overall")
CONTEXTS = ("original", "empty", "shifted")


@dataclass(frozen=True)
class Record:
    roles: tuple
    grades: tuple
    authors: tuple

    @property
    def split(self):
        (w, a), (v, b) = self.roles
        return w == v and a != b and all(r[w] > max(r[a], r[b]) for r in self.grades)

    @property
    def double(self):
        (_, a), (_, b) = self.roles
        return self.split and all(r[a] == r[b] for r in self.grades)


def identify(items, roles):
    if not items or len(items) != 4 or any(k not in roles for k in FILES):
        return
    ids = [s[0] for s in items]
    if len(set(ids)) != 4:
        return
    pairs = []
    grades = []
    for key, slot in zip(FILES, (2, 1), strict=True):
        win, lose = roles[key]
        if win not in ids or lose not in ids or win == lose:
            return
        w, l = ids.index(win), ids.index(lose)
        g = tuple(i[slot] for i in items)
        if None in g or g[w] <= g[l] or w != g.index(max(g)):
            return
        pairs.append((w, l))
        grades.append(g)
    return Record(tuple(pairs), tuple(grades), tuple(i[3] for i in items))


def digest(p, q):
    return sha256((p + "|" + q).encode("utf-8")).hexdigest()


def enroll(all_rows, any_size=4096, split_size=2048):
    panel = {
        "any": set(sorted(all_rows, key=lambda q: digest("four-any", q))[:any_size]),
        "split": set(
            sorted(
                (q for q, v in all_rows.items() if v.split),
                key=lambda q: digest("four-split", q),
            )[:split_size]
        ),
        "double": {q for q, v in all_rows.items() if v.double},
    }
    return {
        q: tuple(q in panel[k] for k in PANELS)
        for q in sorted(set.union(*panel.values()))
    }


def shifts(prefixes, normalized):
    """Derange distinct prompts by same prefix token count. Omit a duplicate neighbor."""
    by = defaultdict(list)
    for q, n in prefixes.items():
        by[n].append(q)
    out = {}
    for group in by.values():
        order = sorted(group, key=lambda q: digest("four-shift", q))
        for x, y in zip(order, order[1:] + order[:1], strict=True):
            if normalized[x] != normalized[y]:
                out[x] = y
    assert len(set(out.values())) == len(out) and all(
        prefixes[x] == prefixes[y] for x, y in out.items()
    )
    return out


def features(row, k):
    """Count each feasible exposure before observing which lower answer wins."""
    w, _ = row.roles[k]
    r = row.grades[k]
    ok = tuple(1 * (x < r[w]) for x in r)
    for j, t in enumerate(ok):
        if t:
            yield (
                j,
                (
                    ("position", ok, w, j),
                    ("source", sum(ok), row.authors[j]),
                    ("both", sum(ok), w, j, row.authors[j]),
                ),
            )


def predict(all_rows, selection, normalized):
    """Excluded lists include all normalized aliases of an enrolled question."""
    block = {normalized[q] for q in selection}
    training = [v for q, v in all_rows.items() if normalized[q] not in block]
    exposed = Counter()
    picked = Counter()
    for row in training:
        for k in range(len(FILES)):
            for j, columns in features(row, k):
                for c in columns:
                    exposed[k, c] += 1
                    picked[k, c] += int(row.roles[k][1] == j)
    out = {}
    for q in selection:
        row = all_rows[q]
        pred = np.full((2, 4), -1.0)
        for k in range(len(FILES)):
            options = list(features(row, k))
            p = 1 / len(options)
            for j, cols in options:
                pred[k, j] = sum(
                    (picked[k, c] + 10 * p) / (exposed[k, c] + 10) for c in cols
                ) / len(cols)
        out[q] = pred
    return out, len(training)
