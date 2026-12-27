"""Cross-version audit helpers for paired preference data.

The caller supplies stable IDs for prompt and answer strings. Neither names nor
model scores are needed for the split audit. A second helper replays the old
first-max and restarted random alternative sampler on a list of graded tuples.
"""

from collections import Counter, defaultdict
from random import Random


def index(records):
    by_q = defaultdict(list)
    for r in records:
        by_q[r[0]].append(r)
    return dict(by_q)


def role(row, train):
    """Both columns in the evaluation pair compared with the older training labels."""
    q, a, b, *_ = row
    options = train.get(q, [])
    if not options:
        return dict(status="absent")
    if len(options) > 1:
        return dict(status="multiple")
    _, left, right, *_ = options[0]
    if a == b or left == right:
        return dict(status="identical")
    val = lambda x: int(x == left) - int(x == right)
    t, u = val(a), val(b)
    exact = t == 1 and u == -1
    reverse = t == -1 and u == 1
    status = (
        "same"
        if exact
        else "reverse"
        if reverse
        else "chosen"
        if 1 in (t, u)
        else "rejected"
        if -1 in (t, u)
        else "neither"
    )
    return dict(status=status, first=t, second=u, delta=t - u)


def overlap(records, train):
    """The denominator is the evaluation file length, including duplicates."""
    count = Counter()
    role_counts = Counter()
    codes = Counter()
    for row in records:
        q, a, b, x, y = row
        opts = train.get(q, [])
        count["questions"] += bool(opts)
        count["multiple"] += len(opts) > 1
        count["both"] += any(z[1] == a and z[2] == b for z in opts)
        count["reverse"] += any(z[1] == b and z[2] == a and b != a for z in opts)
        count["both_scores"] += any(z == row for z in opts)
        count["chosen"] += any(z[1] == a for z in opts)
        count["rejected"] += any(z[2] == b for z in opts)
        count["either"] += any((a in z[1:3] or b in z[1:3]) for z in opts)
        count["tied"] += x == y
        count["same_tie"] += x == y and any(z[1] == a and z[2] == b and z[3] == z[4] for z in opts)
        rel = role(row, train)
        role_counts[rel["status"]] += 1
        if "delta" in rel:
            codes[str(rel["delta"])] += 1
    assert sum(role_counts.values()) == len(records)
    return dict(
        n=len(records),
        unique_questions=len(set(z[0] for z in records)),
        counts=dict(count),
        roles=dict(role_counts),
        codes=dict(codes),
    )


def sample(options):
    """Recreate row-local RNG with no time-dependent secondary choice."""
    if len(set(options)) < 2:
        return None
    idx = max(range(len(options)), key=lambda i: options[i][0])
    rng = Random(42)
    for _ in range(1000):
        j = rng.randrange(len(options))
        if options[j] != options[idx]:
            return idx, j
    raise RuntimeError("sampler unexpectedly failed to choose a distinct tuple")


def compare(row, options):
    if options is None:
        return {"state": "missing"}
    _, a, b, x, y = row
    pair = sample(options)
    if pair is None:
        return {"state": "no distinct tuple"}
    goldc, goldr = pair
    chosen, rejected = options[goldc], options[goldr]
    matched = chosen[1] == a and rejected[1] == b
    scored = chosen[0] == x and rejected[0] == y
    out = dict(
        state="ambiguous",
        width=len(options),
        match=matched,
        match_scores=matched and scored,
        winner=chosen[1] == a,
        win_score=chosen[0] == x and chosen[1] == a,
    )
    positions = lambda txt: [i for i, z in enumerate(options) if z[1] == txt]
    l, r = positions(a), positions(b)
    if len(l) == len(r) == 1 and a != b:
        i, j = l[0], r[0]
        out.update(
            state="exact",
            chosen=i,
            rejected=j,
            first=i == goldc,
            alternative=j == goldr,
            scores=options[i][0] == x and options[j][0] == y,
            tie=x == y,
            earlier=i < j,
            alpha=options[i][2] < options[j][2],
        )
    return out


def replay(records, original):
    tally = Counter()
    states = Counter()
    choices = {k: [[0] * 4 for _ in range(4)] for k in ("all", "ties", "strict")}
    for row in records:
        r = compare(row, original.get(row[0]))
        states[r["state"]] += 1
        if "width" not in r:
            continue
        for k in ("match", "match_scores", "winner", "win_score"):
            tally[k] += r[k]
        if r["state"] != "exact":
            continue
        tally["verified_scores"] += r["scores"]
        if r["width"] != 4:
            continue
        tally["quartets"] += 1
        a, b = r["chosen"], r["rejected"]
        for k in ("all", "ties" if r["tie"] else "strict"):
            choices[k][a][b] += 1
            tally[k + "_n"] += 1
            tally[k + "_earlier"] += r["earlier"]
            tally[k + "_alpha"] += r["alpha"]
            tally[k + "_first_max"] += r["first"]
            tally[k + "_restart_alternative"] += r["alternative"]
            tally[k + "_restart"] += r["match"]
            tally[k + "_quartet_rule"] += b == (2 if a == 0 else 0)
    return dict(n=len(records), states=dict(states), counts=dict(tally), positions=choices)
