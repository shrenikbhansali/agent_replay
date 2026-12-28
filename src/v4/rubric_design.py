"""Select disagreements over four supplied graded answers, independent of policy scores."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import re
import unicodedata
import numpy as np

GROUPS = ("absent", "common", "unused", "neither", "mean_only", "overall_only", "both")
SOURCES = ("mean", "overall")


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def group(s):
    return sha256(normalized(s).encode("utf-8")).hexdigest()


def grams(s):
    tokens = re.findall(r"\w+", normalized(s))
    if not tokens:
        return {("punct", normalized(s))}
    if len(tokens) < 5:
        return {(t,) for t in tokens}
    return {tuple(tokens[j : j + 5]) for j in range(len(tokens) - 4)}


def aliases(unseen, known):
    """Exact set Jaccard join. Only index features from the smaller collection."""
    need = {q: grams(t) for q, t in unseen.items()}
    keys = defaultdict(list)
    for q, word in need.items():
        for s in word:
            keys[s].append(q)
    hits = set()
    for t in known:
        y = grams(t)
        overlap = Counter(
            q for token in y for q in keys.get(token, ()) if q not in hits
        )
        for q, n in overlap.items():
            if 5 * n >= 4 * (len(need[q]) + len(y) - n):
                hits.add(q)
    return hits


@dataclass(frozen=True)
class List:
    grade: tuple
    names: tuple
    role: tuple
    top: tuple
    unused: tuple

    @property
    def tag(self):
        a, b = self.top
        if self.role is None:
            return "common" if a == b else "absent"
        (u, m), (v, o) = self.role
        if (a, b) != (u, v) or a == b:
            return
        return ("neither", "mean_only", "overall_only", "both")[
            int(b == m) + 2 * int(a == o)
        ]

    def panels(self):
        value = {}
        if self.tag is not None:
            value[self.tag] = self.top
        if self.unused:
            value["unused"] = self.unused
        return value


def eligible(opts, pairs):
    if not opts or len(opts) != 4:
        return
    ids = [v[0] for v in opts]
    if len(set(ids)) != 4:
        return
    m, o = [tuple(s[j] for s in opts) for j in [2, 1]]
    if None in m + o:
        return
    top = tuple(v.index(max(v)) if v.count(max(v)) == 1 else -1 for v in (m, o))
    names = tuple(i[3] for i in opts)
    if pairs is None:
        if -1 not in top:
            return List((m, o), names, None, top, ())
        return
    if not all(k in pairs for k in SOURCES):
        return
    assignment = []
    for name in SOURCES:
        p = pairs[name]
        if p is None or not set(p).issubset(ids) or len(set(p)) != 2:
            return
        assignment.append(tuple(ids.index(x) for x in p))
    rest = sorted(set(range(4)) - set(assignment[0]) - set(assignment[1]))
    unused = ()
    if len(rest) == 2:
        i, j = rest
        if (m[i] - m[j]) * (o[i] - o[j]) < 0:
            unused = (i, j) if m[i] > m[j] else (j, i)
    doc = List((m, o), names, tuple(assignment), top, unused)
    return doc if doc.panels() else None


def tally(rows):
    counts = Counter()
    for q, v in rows.items():
        counts.update(v.panels().keys())
    return {k: counts[k] for k in GROUPS}


def design(reader, selection):
    """Construct sparse panel indices and map each complete list to its source."""
    names = sorted({t for q in selection for t in reader[q].names})
    ids = {v: i for i, v in enumerate(names)}
    roles = np.full((len(selection), len(GROUPS), 2), -1, int)
    grade = []
    source = []
    for i, q in enumerate(selection):
        r = reader[q]
        for panel, pair in r.panels().items():
            roles[i, GROUPS.index(panel)] = pair
        grade.append(r.grade)
        source.append([ids[v] for v in r.names])
    return names, np.asarray(grade, float), np.asarray(source, int), roles


def screen(roles, grades):
    assert roles.shape == (len(grades), len(GROUPS), 2)
    assert grades.shape == (len(roles), 2, 4) and np.isfinite(grades).all()
    has = (roles >= 0).all(2)
    assert np.array_equal(has, (roles >= 0).any(2))
    assert has.any(1).all() and np.all(has[:, :2].sum(1) <= 1)
    assert not np.any(has[:, :2].any(1) & has[:, 2:].any(1))
    assert not has[:, 3:].any(1).any() or np.all(has[:, 3:].sum(1) <= 1)
    for i, k in enumerate(GROUPS):
        idx = np.flatnonzero(has[:, i])
        a, b = roles[idx, i].T
        if k != "unused":
            for j, v in enumerate([a, b]):
                g = grades[idx, j]
                assert np.array_equal(v, np.argmax(g, 1))
                assert np.all((g == np.max(g, 1, keepdims=True)).sum(1) == 1)
        if k != "common":
            assert np.all(grades[idx, 0, a] > grades[idx, 0, b])
            assert np.all(grades[idx, 1, a] < grades[idx, 1, b])
        else:
            assert np.array_equal(a, b)
    return has
