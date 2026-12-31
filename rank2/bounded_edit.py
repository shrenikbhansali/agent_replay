"""Sharp one-slot, tie-partition-preserving K=T sensitivity under fixed margins.

The archive entry point is Slurm-only. Synthetic uses need only ordinary lists.
A row in this module is specific to one judge and one prompt.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from math import frexp, gcd, isfinite, lcm, ldexp, sqrt
import os
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Grid:
    """Adjacent finite binary levels. Both signs of zero occupy a single level."""
    name: str
    precision: int
    emin: int
    emax: int

    @property
    def limit(self):
        return ((self.emax-self.emin+2) << (self.precision-1)) - 1

    def code(self, x):
        if x == 0:
            return 0
        if not isfinite(x):
            return None
        k = self.precision - 1
        e = max(self.emin, frexp(abs(x))[1]-1)
        if e > self.emax:
            return None
        sig = ldexp(abs(x), k-e)
        if not sig.is_integer() or sig == 0:
            return None
        code = ((e-self.emin) << k) + int(sig)
        return code if x > 0 else -code

    def value(self, code):
        if abs(code) > self.limit:
            return None
        k = self.precision - 1
        e = max(0, (abs(code) >> k)-1)
        x = ldexp(float(abs(code) - (e << k)), self.emin+e-k)
        return x if code >= 0 else -x


GRIDS = (Grid('bf16', 8, -126, 127), Grid('fp16', 11, -14, 15),
         Grid('fp32', 24, -126, 127), Grid('fp64', 53, -1022, 1023))


@lru_cache(maxsize=250000)
def exact(x):
    return Fraction(x)


def top(labels, scores, scale):
    peak = max(scores)
    active = [y for y, s in zip(labels, scores) if s == peak]
    return sum(active) * (scale // len(active))


@dataclass(frozen=True)
class Move:
    row: int
    slot: int
    grade: int
    old: float
    lower: float | None
    upper: float | None
    shift: int                 # change in grid wins, exact integer
    gain: int                  # change in integrated top grade times scale
    full: bool                 # crossed every opposite slot
    up: bool

    @property
    def boundary(self):
        return self.lower if self.up else self.upper

    def inside(self, x):
        return ((self.lower is None or x > self.lower)
                and (self.upper is None or x < self.upper))


class Row:
    def __init__(self, i, labels, scores, source):
        self.i = i
        self.y = tuple(map(int, labels))
        self.s = tuple(map(float, scores))
        t = len(self.y)
        require(t and len(self.s) == t and all(x in (0, 1) for x in labels), 'labels')
        require(all(map(isfinite, self.s)), 'scores')
        self.group = (str(source), sum(self.y))
        self.scale = lcm(*range(1, t+1))
        self.initial = top(self.y, self.s, self.scale)
        self.count = Counter(self.s)
        self.spread = exact(max(self.s)) - exact(min(self.s))
        vals = [exact(x) for x in self.s]
        self.variance = (t*sum(x*x for x in vals)-sum(vals)**2)/(t*t)
        self.moves = tuple(self._moves())

    def _moves(self):
        n = len(self.s)
        if len(set(self.y)) < 2:
            return
        for g in (0, 1):
            opposite = sorted(x for x, y in zip(self.s, self.y) if y != g)
            width = len(opposite)
            alone = n-width == 1
            for i, (x, y) in enumerate(zip(self.s, self.y)):
                if y != g or self.count[x] != 1:
                    continue
                before = bisect_left(opposite, x)
                if alone:
                    # Only this endpoint of its grade. Every file has the same
                    # comparisons, so partial crossings are possible too.
                    levels = sorted(set(opposite))
                    slots = zip([None]+levels, levels+[None])
                elif before == 0:
                    slots = [(opposite[-1], None)]
                elif before == width:
                    slots = [(None, opposite[0])]
                else:
                    continue
                rest = top(self.y[:i]+self.y[i+1:], self.s[:i]+self.s[i+1:], self.scale)
                for lo, hi in slots:
                    after = 0 if lo is None else bisect_right(opposite, lo)
                    if before == after:
                        continue
                    shift = (after-before)*(2*g-1)
                    grade = g*self.scale if after == width else rest
                    gain = grade-self.initial
                    require(shift*gain >= 0, 'nonmonotone gain')
                    yield Move(self.i, i, g, x, lo, hi, shift, gain, abs(shift) == width,
                               after > before)


@dataclass(frozen=True)
class Choice:
    move: Move
    target: float             # excluded endpoint for the open real relaxation
    ratio: Fraction
    sd2: Fraction
    steps: int
    cdf: Fraction | None


class Judge:
    def __init__(self, labels, scores, strata):
        self.rows = tuple(Row(i, y, s, g) for i, (y, s, g) in
                          enumerate(zip(labels, scores, strata, strict=True)))
        require(self.rows and len({len(r.y) for r in self.rows}) == 1, 'slate width')
        self.t = len(self.rows[0].s)
        self.scale = self.rows[0].scale
        self.start = sum(r.initial for r in self.rows)
        self.pool = Counter(x for r in self.rows for x in r.s)
        self.levels = sorted(self.pool)
        self.fit = {grid.name: sum(count for x, count in self.pool.items()
                                   if grid.code(x) is not None) for grid in GRIDS}
        total = len(self.rows)*self.t
        self.grid = next(g for g in GRIDS if self.fit[g.name] == total)
        self.codes = {x: self.grid.code(x) for x in self.levels}
        self.ranks = {}
        below = 0
        for x in self.levels:
            self.ranks[x] = 2*below+self.pool[x]
            below += self.pool[x]
        self.choices = {domain: [] for domain in ('real', 'grid', 'observed')}
        for r in self.rows:
            for move in r.moves:
                for domain in self.choices:
                    value = self.nearest(move, domain)
                    if value is not None:
                        self.choices[domain].append(self.price(move, value))

    def nearest(self, m, domain):
        """Infimum for real-valued edits, attained minimum on the two discrete domains."""
        if domain == 'real':
            return m.boundary
        step = 1 if m.up else -1
        if domain == 'observed':
            idx = (bisect_right(self.levels, m.boundary) if m.up
                   else bisect_left(self.levels, m.boundary)-1)
        elif domain == 'grid':
            idx = self.codes[m.boundary]+step
        else:
            raise ValueError('unknown domain')
        while True:
            if domain == 'observed':
                if not 0 <= idx < len(self.levels):
                    return None
                v = self.levels[idx]
            else:
                v = self.grid.value(idx)
            if v is None or not m.inside(v):
                return None
            if v not in self.rows[m.row].count:
                return v
            idx += step

    def price(self, m, target):
        r = self.rows[m.row]
        delta = abs(exact(target)-exact(m.old))
        rank = None
        if target in self.ranks:
            rank = Fraction(abs(self.ranks[target]-self.ranks[m.old]), 2*len(self.rows)*self.t)
        return Choice(m, target, delta/r.spread, delta**2/r.variance,
                      abs(self.grid.code(target)-self.codes[m.old]), rank)

    def check(self, picks, domain):
        """Independent verification of every altered comparison and top tie."""
        require(domain in ('observed', 'grid'), 'open infima have no endpoint witness')
        groups, used, gain = Counter(), set(), 0
        for x in picks:
            m = x.move
            r = self.rows[m.row]
            require(m.row not in used and r.s[m.slot] == m.old, 'wrong cell')
            used.add(m.row)
            require(x.target != m.old and self.grid.code(x.target) is not None, 'wrong grid')
            require(domain != 'observed' or x.target in self.pool, 'new score level')
            s = list(r.s)
            s[m.slot] = x.target
            require(r.count[m.old] == 1 and x.target not in r.count, 'tie changed')
            shift = 0
            for i, y in enumerate(r.y):
                if y == r.y[m.slot]:
                    continue
                a, b = (i, m.slot) if y else (m.slot, i)
                shift += int(s[a] > s[b])-int(r.s[a] > r.s[b])
            require(shift == m.shift, 'different grid shift')
            require(r.y.count(m.grade) == 1 or abs(shift) == r.y.count(1-m.grade),
                    'partial crossing in a non-singleton grade')
            groups[r.group] += shift
            active = [r.y[i] for i in range(self.t) if s[i] == max(s)]
            difference = Fraction(sum(active), len(active))*self.scale-r.initial
            require(difference == m.gain, 'incorrect utility gain')
            require(x == self.price(m, x.target), 'incorrect price')
            gain += m.gain
        require(not any(groups.values()), 'nonzero stratum shift')
        return gain


@dataclass(frozen=True)
class Bound:
    gain: int
    edits: int
    picks: tuple = ()


EMPTY = (Bound(0, 0), Bound(0, 0))


def solve(choices, trace=False, engine='auto'):
    """Min and max signed utility gain at zero aggregate shift for one stratum.

    A secondary objective minimizes edited slots at the extremum. Big Python
    integers are used unless a precomputed bound makes int64 provably safe.
    """
    rows = defaultdict(list)
    unit = 0
    for c in choices:
        rows[c.move.row].append(c)
        unit = gcd(unit, c.move.gain)
    if not unit:
        return EMPTY
    work = []
    for options in rows.values():
        lo = min(0, min(c.move.shift for c in options))
        hi = max(0, max(c.move.shift for c in options))
        work.append((lo, hi, options))
    work.sort(key=lambda z: z[1]-z[0])
    size = len(work)+1
    low, high = sum(z[0] for z in work), sum(z[1] for z in work)
    if low == 0 or high == 0:
        return EMPTY
    maximum = sum(max(abs(c.move.gain) for c in z[2])//unit for z in work)*size+size
    vector = (engine == 'numpy' or engine == 'auto' and (high-low)*sum(
        len(z[2])+1 for z in work) > 18000) and maximum < 1 << 59
    if vector:
        import numpy as np
        states = np.zeros((2, 1), dtype=np.int64)
    else:
        states = {0: (0, 0)}
    history = []
    left, right = 0, 0
    minus = -4*maximum
    for lo, hi, options in work:
        low -= lo
        high -= hi
        a, b = max(left+lo, -high), min(right+hi, -low)
        acts = [(0, (0, 0), None)]
        for c in options:
            g = c.move.gain//unit*size
            acts.append((c.move.shift, (-g-1, g-1), c))
        if trace:
            history.append((states, left, right, acts))
        if vector:
            fresh = np.full((2, b-a+1), minus, dtype=np.int64)
            for shift, ds, _ in acts:
                u, v = max(a, left+shift), min(b, right+shift)
                if u > v:
                    continue
                ix = slice(u-a, v-a+1)
                old = states[:, u-shift-left:v-shift-left+1]
                np.maximum(fresh[:, ix], old+np.asarray(ds, dtype=np.int64)[:, None],
                           out=fresh[:, ix])
        else:
            fresh = {}
            for s, (x, y) in states.items():
                for shift, (dx, dy), _ in acts:
                    t = s+shift
                    if a <= t <= b:
                        oldx, oldy = fresh.get(t, (minus, minus))
                        fresh[t] = max(oldx, x+dx), max(oldy, y+dy)
        states, left, right = fresh, a, b

    def read(table, start, j, t):
        return int(table[j, t-start]) if vector else table.get(t, (minus, minus))[j]

    def endpoint(j):
        score = read(states, left, j, 0)
        gain = (score+size-1)//size
        count = gain*size-score
        path = []
        if trace:
            s = 0
            for table, start, end, acts in reversed(history):
                for d, ds, choice in acts:
                    if start <= s-d <= end and read(table, start, j, s-d)+ds[j] == score:
                        if choice is not None:
                            path.append(choice)
                        s -= d
                        score -= ds[j]
                        break
                else:
                    raise RuntimeError('no predecessor')
            require(s == score == 0 and len(path) == count, 'invalid backtrack')
        return Bound((2*j-1)*gain*unit, count, tuple(path))
    return endpoint(0), endpoint(1)


class Frontier:
    """Cache stratum subproblems shared by fixed caps and threshold searches."""
    def __init__(self, judge, domain, metric):
        self.judge = judge
        self.domain = domain
        self.metric = metric
        self.groups, self.cache = [], {}
        groups = defaultdict(list)
        for x in judge.choices[domain]:
            groups[judge.rows[x.move.row].group].append(x)
        self.events = set()
        for g, candidates in groups.items():
            # Within identical shift and gain, only a cheapest action is needed.
            keep = {}
            for c in sorted(candidates, key=self.cost):
                keep.setdefault((c.move.row, c.move.shift, c.move.gain), c)
            acts = tuple(keep.values())
            fees = tuple(self.cost(c) for c in acts)
            self.groups.append((g, fees, acts))
            self.events.update(fees)

    def cost(self, choice):
        return getattr(choice, self.metric)

    def bounds(self, cap=None, *, event=False, trace=False):
        # At an open-domain breakpoint, event=True means the right-hand limit.
        bisect = bisect_left if self.domain == 'real' and not event else bisect_right
        gains, edits, picks = [0, 0], [0, 0], [[], []]
        for g, fees, acts in self.groups:
            k = len(fees) if cap is None else bisect(fees, cap)
            if not k:
                continue
            key = (g, k)
            if trace:
                ends = solve(acts[:k], True)
            else:
                if key not in self.cache:
                    self.cache[key] = solve(acts[:k])
                ends = self.cache[key]
            for j, b in enumerate(ends):
                gains[j] += b.gain
                edits[j] += b.edits
                picks[j].extend(b.picks)
        return tuple(Bound(gains[j], edits[j], tuple(picks[j])) for j in range(2))


def swap_edges(judge):
    """Admissible swaps of two existing values, both crossing every opponent.

    A swap stays within grade, composition and source. Keep only the cheapest
    realization of each (pair of prompts, net gain) for the row-range metric.
    """
    groups = defaultdict(lambda: ([], []))
    for r in judge.rows:
        for m in r.moves:
            if m.full:
                groups[r.group, m.grade][int(m.up)].append(m)
    keep = {}
    for down, up in groups.values():
        for a in up:
            r = judge.rows[a.row]
            for b in down:
                g = a.gain+b.gain
                if not g or a.row == b.row or not a.inside(b.old) or not b.inside(a.old):
                    continue
                s = judge.rows[b.row]
                if b.old in r.count or a.old in s.count:
                    continue
                require(a.shift + b.shift == 0, 'swap imbalance')
                key = (min(a.row, b.row), max(a.row, b.row), g)
                cap = abs(exact(a.old)-exact(b.old))/min(r.spread, s.spread)
                if key not in keep or cap < keep[key][0]:
                    keep[key] = cap, a, b
    return sorted(keep.values(), key=lambda z: (-abs(z[1].gain+z[2].gain), z[0]))


def swap_path(judge, caps):
    edges = swap_edges(judge)
    best = list(EMPTY)
    path = []
    for cap in caps:
        state = [set(), set()]
        picks = [[], []]
        for price, a, b in edges:
            j = int(a.gain+b.gain > 0)
            if cap is not None and price > cap or a.row in state[j] or b.row in state[j]:
                continue
            state[j].update([a.row, b.row])
            picks[j].extend([judge.price(a, b.old), judge.price(b, a.old)])
        for j, chosen in enumerate(picks):
            gain = judge.check(chosen, 'observed')
            require(Counter((judge.rows[x.move.row].group, x.move.grade, x.move.old)
                            for x in chosen) ==
                    Counter((judge.rows[x.move.row].group, x.move.grade, x.target)
                            for x in chosen), 'score histogram changed')
            if (abs(gain), -len(chosen)) > (abs(best[j].gain), -best[j].edits):
                best[j] = Bound(gain, len(chosen), tuple(chosen))
        path.append(tuple(best))
    return path


def describe(values):
    values = sorted(values)
    if not values:
        return None
    return dict(zip(('min', 'p10', 'median', 'p90', 'max'),
                    (float(values[(len(values)-1)*p//100]) for p in (0, 10, 50, 90, 100))))


def diagnostic(judge):
    mixed = [r for r in judge.rows if len(set(r.y)) == 2]
    return dict(grid=judge.grid.name, representable=judge.fit, levels=len(judge.levels),
                mixed=len(mixed), mixed_with_tie=sum(len(r.count) < judge.t for r in mixed),
                mixed_top_grade=sum(r.initial not in (0, judge.scale) for r in mixed),
                singleton_grade=sum(min(Counter(r.y).values()) == 1 for r in mixed),
                range=describe(r.spread for r in mixed),
                sd=describe(sqrt(float(r.variance)) for r in mixed),
                structurally_movable=sum(bool(r.moves) for r in mixed),
                minimum_flip_infima=describe(
                    min(x.ratio for x in group)
                    for group in _by_row(x for x in judge.choices['real'] if x.move.gain).values()))


def _by_row(values):
    groups = defaultdict(list)
    for x in values:
        groups[x.move.row].append(x)
    return groups


def winners(lower, upper):
    return [j for j, x in enumerate(upper)
            if x > max(v for i, v in enumerate(lower) if i != j)]


def bounds_report(judges, endpoints):
    base = [j.start for j in judges]
    den = len(judges[0].rows)*judges[0].scale
    low = [v + pair[0].gain for v, pair in zip(base, endpoints)]
    high = [v + pair[1].gain for v, pair in zip(base, endpoints)]
    original = [j for j, v in enumerate(base) if v == max(base)]
    leaders = winners(low, high)
    new = sorted(set(leaders)-set(original))
    reverse = [(a, b) for a in range(len(low)) for b in range(len(low))
               if base[a] > base[b] and low[a] < high[b]]
    solo = [j for j in range(len(low)) if j not in original and (
        high[j] > max(base) or all(base[j] > (low[i] if i in original else base[i])
                                   for i in range(len(low)) if i != j) and len(original) == 1)]
    return dict(low=[v/den for v in low], high=[v/den for v in high],
                low_num=list(map(str, low)), high_num=list(map(str, high)),
                edits_low=[p[0].edits for p in endpoints], edits_high=[p[1].edits for p in endpoints],
                winners=leaders, new=new, all_winners=len(leaders) == len(base),
                one_judge_new=solo, reversed_pairs=reverse,
                max_new_margin=max(((high[j]-max(v for i, v in enumerate(low) if i != j))/den
                                    for j in range(len(low)) if j not in original), default=None))


def encode_proof(proofs, key, j, choices):
    body = sorted([x.move.row, x.move.slot, float(x.target).hex()] for x in choices)
    proofs.setdefault(key, {})[str(j)] = body
    return hashlib.sha256(json.dumps(body, separators=(',', ':')).encode()).hexdigest()


def certify(judges, leader, endpoints, domain, metric, cap, key, proofs):
    """Replay a strict-winner witness using only those endpoint changes needed."""
    values = [j.start for j in judges]
    den = len(judges[0].rows)*judges[0].scale
    detail, all_changes = {}, []
    goal = values[leader]+endpoints[leader][1].gain
    for a, judge in enumerate(judges):
        b = endpoints[a][int(a == leader)]
        if not b.edits or a != leader and values[a] < goal:
            continue
        require(b.edits == len(b.picks), 'missing edits')
        require(cap is None or all(getattr(x, metric) <= cap for x in b.picks), 'over cap')
        delta = judge.check(b.picks, domain)
        require(delta == b.gain, 'unverified gain')
        values[a] += delta
        all_changes.extend(b.picks)
        detail[str(a)] = dict(
            edits=b.edits, raw=describe(abs(exact(x.target)-exact(x.move.old)) for x in b.picks),
            range_ratio=describe(x.ratio for x in b.picks),
            sd=describe(sqrt(float(x.sd2)) for x in b.picks),
            steps=describe(x.steps for x in b.picks),
            cdf=describe(x.cdf for x in b.picks) if domain == 'observed' else None,
            fraction=b.edits/(len(judge.rows)*judge.t),
            sha256=encode_proof(proofs, key, a, b.picks))
    margin = values[leader]-max(v for i, v in enumerate(values) if i != leader)
    require(margin > 0, 'not a unique leader')
    return dict(leader=leader, margin=margin/den, edited=len(all_changes),
                table_fraction=len(all_changes)/(len(judges[0].rows)*judges[0].t*len(judges)),
                partial_crossings=sum(not x.move.full for x in all_changes), models=detail)


def event_report(metric, v):
    if v is None:
        return dict(cap=None, exact=None)
    return dict(cap=sqrt(float(v)) if metric == 'sd2' else float(v), exact=str(v))


def exact_front(judges, domain, metric, caps, proofs):
    solvers = [Frontier(j, domain, metric) for j in judges]
    events = sorted(set().union(*(z.events for z in solvers)))
    cache = {}

    def evaluate(v, event=False):
        key = (v, domain == 'real' and event)
        if key not in cache:
            bounds = [z.bounds(v, event=event) for z in solvers]
            cache[key] = bounds_report(judges, bounds)
        return cache[key]

    def onset(field):
        if not events or not evaluate(None)[field]:
            return None
        lo, hi = -1, len(events)-1
        while hi-lo > 1:
            mid = (lo+hi)//2
            if evaluate(events[mid], True)[field]:
                hi = mid
            else:
                lo = mid
        t = events[hi]
        before = evaluate(0 if lo == -1 else events[lo], True)
        after = evaluate(t, True)
        require(not before[field] and after[field], 'invalid crossing')
        result = dict(**event_report(metric, t), open=domain == 'real',
                      previous_event=event_report(metric, 0 if lo == -1 else events[lo]),
                      winners_before=before['winners'], winners_after=after['winners'],
                      new_before=before['new'], new_after=after['new'])
        if field in ('new', 'one_judge_new') and domain != 'real':
            ends = [z.bounds(t, trace=True) for z in solvers]
            require(bounds_report(judges, ends) == after, 'inconsistent backtrack')
            leader = after[field][0]
            key = domain+'_'+metric
            if field == 'one_judge_new':
                key += '_one_judge'
                best = max(range(len(judges)), key=lambda j: judges[j].start)
                changed = leader if judges[leader].start+ends[leader][1].gain > judges[best].start else best
                ends = [pair if a == changed else EMPTY for a, pair in enumerate(ends)]
            result['witness'] = certify(judges, leader, ends, domain, metric, t, key, proofs)
        return result

    return dict(domain=domain, metric=metric, exact=True, num_events=len(events),
                caps=[dict(**event_report(metric, v), **evaluate(v)) for v in caps],
                first_new=onset('new'), first_all=onset('all_winners'),
                first_one_judge=onset('one_judge_new') if metric == 'ratio' else None)


def swap_front(judges, caps, proofs):
    paths = [swap_path(j, caps) for j in judges]
    table, witness = [], None
    for cap, ends in zip(caps, zip(*paths)):
        rep = bounds_report(judges, ends)
        if rep['new'] and witness is None:
            witness = dict(**event_report('ratio', cap),
                           **certify(judges, rep['new'][0], ends, 'observed', 'ratio', cap,
                                     'swap_ratio', proofs))
        table.append(dict(**event_report('ratio', cap), **rep))
    return dict(domain='swap', metric='ratio', exact=False, caps=table,
                first_sampled_witness=witness)


def _prices(spec, square=False):
    return tuple(Fraction(x)**(2 if square else 1) for x in spec.split()) + (None,)


RANGE = _prices('0 .01 .025 .05 .1 .2 .25 1/3 .5 .75 1 1.01 1.25 2')
POLICIES = [('real', 'ratio', RANGE), ('grid', 'ratio', RANGE), ('observed', 'ratio', RANGE),
            ('grid', 'sd2', _prices('0 .05 .1 .25 .5 1 1.5 2 3 4 6 8', True)),
            ('grid', 'steps', _prices('0 1 2 4 8 16 32 64 128 256 512 1024 4096 1048576')),
            ('observed', 'cdf', _prices('0 .001 .005 .01 .025 .05 .1 .2 .25 .5 1'))]


def analyze(judges, verbose=False):
    require(len(judges) >= 2 and len({(len(j.rows), j.t) for j in judges}) == 1, 'panel shapes')
    den = len(judges[0].rows)*judges[0].scale
    report = dict(n=len(judges[0].rows), t=judges[0].t, denominator=str(den),
                  strata=len({r.group for r in judges[0].rows}),
                  original_leaders=[a for a, j in enumerate(judges)
                                    if j.start == max(z.start for z in judges)],
                  base=[j.start/den for j in judges], base_num=[str(j.start) for j in judges],
                  diagnostics=[diagnostic(j) for j in judges])
    front, proofs = {}, {}
    for domain, metric, caps in POLICIES:
        name = domain+'_'+metric
        result = exact_front(judges, domain, metric, caps, proofs)
        front[name] = result
        if verbose:
            print(name, 'first new and all winner caps',
                  *((result[f] or {}).get('cap') for f in ('first_new', 'first_all')),
                  'unbounded winners', result['caps'][-1]['winners'], flush=True)
    front['swap_ratio'] = swap_front(judges, RANGE, proofs)
    for outer, inner in zip(('real', 'grid', 'observed'), ('grid', 'observed', 'swap')):
        for a, b in zip(front[outer+'_ratio']['caps'], front[inner+'_ratio']['caps']):
            require(all(int(x) <= int(y) for x, y in zip(a['low_num'], b['low_num'])) and
                    all(int(x) >= int(y) for x, y in zip(a['high_num'], b['high_num'])),
                    'broken domain containment')
    report['front'] = front
    return report, proofs


def run(task, part, output):
    from rank2.panel import load
    import gzip
    p = load(task, part)
    x = p.cached()
    print('Starting', task, part, flush=True)
    y = x.y.tolist()
    judges = [Judge(y, x.s[:, :, a].tolist(), x.strata.tolist()) for a in range(len(x.models))]
    report, proofs = analyze(judges, True)
    report.update(task=task, part=part, source=p.fingerprint(), cached=x.fingerprint(),
                  models=list(map(str, x.models)))
    name = f'{task}_{part}_bounded'
    (output/(name+'_proofs.json.gz')).write_bytes(gzip.compress(
        json.dumps(proofs, separators=(',', ':'), sort_keys=True).encode(), mtime=0))
    (output/(name+'.json')).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(name, 'swap witness at sampled cap',
          (report['front']['swap_ratio']['first_sampled_witness'] or {}).get('cap'), flush=True)
    exact.cache_clear()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', nargs='+', choices=['gsm', 'college_math'])
    args = parser.parse_args()
    require(os.environ.get('SLURM_JOB_ID') and os.environ.get('RANK_PRIVATE'),
            'archive analysis requires rank2/cpu.sh on Slurm')
    for task in args.tasks:
        for role in ('selection', 'deployment'):
            run(task, role, Path(os.environ['RANK_PRIVATE']))
