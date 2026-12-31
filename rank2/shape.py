"""Sharp mean rank-profile sensitivity with exact primal and dual certificates.

Only the standard library is required. Spans are {budget: (lo, hi)} in [0,1]
units. A cap limits the sum of positive adjacent changes in the mean profile.
Zero means nonincreasing, None unrestricted. All arithmetic is rational.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, gcd, lcm
from operator import index


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _q(v):
    if isinstance(v, Q):
        # Fractions built from NumPy scalars may still hold fixed-width ints.
        return Q(int(v.numerator), int(v.denominator))
    return Q(str(v))


def _int(v):
    if isinstance(v, str):
        _check(str(int(v)) == v, 'expected canonical integer')
        return int(v)
    _check(not isinstance(v, bool), 'unexpected boolean')
    return index(v)


def variation(profile):
    """V(x) = sum_i max(0, x[i+1]-x[i]), in probability units."""
    v = tuple(map(_q, profile))
    return sum((b-a for a, b in zip(v, v[1:]) if b > a), Q())


@lru_cache(maxsize=2048)
def _row(t, k):
    return tuple(comb(j, k-1) for j in reversed(range(t)))


def _dot(a, b):
    return sum(map(int.__mul__, a, b))


class _Inputs:
    def __init__(self, t, span, cap):
        self.t = _int(t)
        _check(self.t >= 2, 'expected at least two ranks')
        bands = {}
        for raw, (left, right) in span.items():
            k = _int(raw)
            _check(k not in bands and 1 <= k <= self.t, 'bad or repeated report budget')
            lo, hi = max(Q(0), _q(left)), min(Q(1), _q(right))
            _check(lo <= hi, 'empty individual report interval')
            bands[k] = lo, hi
        self.span = dict(sorted(bands.items()))
        self.keys = tuple(self.span)
        self.raw = tuple(_row(self.t, k) for k in self.keys)
        self.dens = tuple(comb(self.t, k) for k in self.keys)
        self.cap = None if cap is None else _q(cap)
        _check(self.cap is None or self.cap >= 0, 'negative upward variation')
        self.meta = dict(t=self.t, cap=None if self.cap is None else str(self.cap),
                         span={str(k): [str(a), str(b)] for k, (a, b) in self.span.items()})


def _word_best(scores, cost, monotone):
    """Price a binary grade word with a charge for every 0-to-1 transition."""
    if monotone:
        best = total = mask = 0
        for i, v in enumerate(scores):
            total += v
            if total > best:
                best, mask = total, (1 << (i+1))-1
        return best, mask
    if cost == 0:
        return (sum(v for v in scores if v > 0),
                sum(1 << i for i, v in enumerate(scores) if v > 0))
    low, high = 0, scores[0]
    a, b = 0, 1
    for i, v in enumerate(scores[1:], 1):
        one, bits = (low-cost, a) if low-cost > high else (high, b)
        if high > low:
            low, a = high, b
        high, b = one+v, bits | (1 << i)
    return (low, a) if low >= high else (high, b)


def _rises(mask):
    return ((mask >> 1) & ~mask).bit_count()


def _word_score(mask, raw):
    return sum(v for i, v in enumerate(raw) if mask >> i & 1)


class _Simplex:
    """Implicit binary-word LP. The basis uses at most 2*len(span)+2 rows.

    The tableau stores d B^{-1}, d B^{-1} B_ref and d B^{-1} b, all integral,
    with d=|det B|. b is the RHS scaled by a common denominator. B_ref gives
    symbolic lexicographic perturbations, reset at the end of phase one.
    """
    def __init__(self, data):
        self.data = data
        m = self.m = len(data.keys)
        self.monotone = data.cap == 0
        self.charge = data.cap is not None and 0 < data.cap < data.t//2
        self.size = n = 1+2*m+int(self.charge)
        values = [Q(1)]
        for end in (1, 0):
            values.extend(data.span[k][end]*d for k, d in zip(data.keys, data.dens))
        if self.charge:
            values.append(data.cap)
        self.scale = lcm(*(v.denominator for v in values))
        self.tab = []
        self.basis = [('w', 0)] + [('u', j) for j in range(m)] + [('a', j) for j in range(m)]
        if self.charge:
            self.basis.append(('v', 0))
        self.slacks = {('u', i): (1+i, 1) for i in range(m)}
        self.slacks.update({('l', i): (1+m+i, -1) for i in range(m)})
        if self.charge:
            self.slacks['v', 0] = n-1, 1
        self.artificial = {('a', i): (1+m+i, 1) for i in range(m)}
        self.columns = {}
        self.det = 1
        for j, v in enumerate(values):
            unit = [int(i == j) for i in range(n)]
            self.tab.append(unit*2 + [int(v*self.scale)])

    def _column(self, key):
        if key in self.columns:
            return self.columns[key]
        n = self.size
        kind, ident = key
        if kind == 'w':
            vals = [_word_score(ident, raw) for raw in self.data.raw]
            col = [1]+vals+vals
            if self.charge:
                col.append(_rises(ident))
        else:
            row, value = (self.artificial if kind == 'a' else self.slacks)[key]
            col = [0]*n
            col[row] = value
        self.columns[key] = col
        return col

    def _pivot(self, entering):
        col, n = self._column(entering), self.size
        direction = [_dot(row[:n], col) for row in self.tab]
        leave = None
        for i, x in enumerate(direction):
            if x <= 0:
                continue
            if leave is None:
                leave = i
                continue
            a, b, y = self.tab[i], self.tab[leave], direction[leave]
            diff = a[-1]*y - b[-1]*x
            if diff == 0:
                for j in range(n, 2*n):
                    diff = a[j]*y - b[j]*x
                    if diff:
                        break
            if diff < 0:
                leave = i
        _check(leave is not None, 'unexpected unbounded LP')
        u = direction[leave]
        pivot = self.tab[leave]
        for i, (v, row) in enumerate(zip(direction, self.tab)):
            if i != leave:
                if v:
                    updated = [(u*x-v*y)//self.det for x, y in zip(row, pivot)]
                elif u != self.det:
                    updated = [u*x//self.det for x in row]
                else:
                    continue
                _check(updated[-1] >= 0, 'lost primal feasibility')
                self.tab[i] = updated
        self.det = u
        self.basis[leave] = entering

    def optimize(self, mode, k=None, sign=1):
        data, m, n = self.data, self.m, self.size
        phase = mode == 'phase'
        minimum = mode == 'minimum'
        target = None if k is None else _row(data.t, k)
        slacks = dict(self.slacks)
        if phase:
            slacks.update(self.artificial)
        while True:
            p = [0]*n
            for (kind, ident), row in zip(self.basis, self.tab):
                if phase:
                    c = -int(kind == 'a')
                elif kind != 'w':
                    continue
                elif minimum:
                    c = -_rises(ident)
                else:
                    c = sign*_word_score(ident, target)
                if c:
                    for j in range(n):
                        p[j] += c*row[j]
            net = [p[i+1]+p[i+1+m] for i in range(m)]
            residual = [0]*data.t if target is None else [sign*self.det*x for x in target]
            for a, raw in zip(net, data.raw):
                if a:
                    residual = [v-a*x for v, x in zip(residual, raw)]
            price = p[-1] if self.charge else 0
            value, mask = _word_best(residual, price + int(minimum)*self.det, self.monotone)
            improvement, entering = value-p[0], ('w', mask)
            for key, (i, v) in slacks.items():
                gain = -p[i]*v - int(key[0] == 'a')*self.det
                if gain > improvement:
                    improvement, entering = gain, key
            if improvement <= 0:
                break
            self._pivot(entering)
        scale = self.det*(comb(data.t, k) if k is not None else 1)
        coefs = {str(b): str(Q(a*d, scale))
                 for b, a, d in zip(data.keys, net, data.dens) if a}
        return dict(coef=coefs, penalty=str(Q(price, scale)))

    def phase_one(self):
        if not any(lo for lo, hi in self.data.span.values()):
            # The zero word with zero artificial mass is already feasible.
            cert = None
        else:
            cert = self.optimize('phase')
        if any(col[0] == 'a' and row[-1] > 0 for col, row in zip(self.basis, self.tab)):
            return cert
        n = self.size
        for i, (kind, ident) in enumerate(self.basis):
            if kind == 'a':
                # The lower slack is the negative of this basic artificial column.
                self.basis[i] = ('l', ident)
                self.tab[i] = [-v for v in self.tab[i]]
            self.tab[i][n:2*n] = [self.det*int(i == j) for j in range(n)]
        return None

    def profile(self):
        den = self.scale*self.det
        vals = [0]*self.data.t
        for (kind, mask), row in zip(self.basis, self.tab):
            if kind == 'w' and row[-1]:
                for i in range(self.data.t):
                    if mask >> i & 1:
                        vals[i] += row[-1]
        factor = gcd(den, *vals)
        return den//factor, tuple(v//factor for v in vals)


def _encode(profile):
    den, vals = profile
    return [str(den), [str(v) for v in vals]]


def _number(profile, k):
    den, vals = profile
    return Q(_dot(_row(len(vals), k), vals), den*comb(len(vals), k))


def _var(profile):
    den, vals = profile
    return Q(sum(b-a for a, b in zip(vals, vals[1:]) if b > a), den)


def _decode(data, raw):
    den, vals = raw
    den, vals = _int(den), tuple(map(_int, vals))
    _check(den > 0 and len(vals) == data.t and all(0 <= v <= den for v in vals), 'bad profile')
    profile = den, vals
    for k, (lo, hi) in data.span.items():
        _check(lo <= _number(profile, k) <= hi, 'profile violates a reported value')
    _check(data.cap is None or _var(profile) <= data.cap, 'profile violates the variation cap')
    return profile


def _dual(data, proof, k=None, sign=1, minimum=False):
    """A telescoping upper proof independent of basis construction and word pricing."""
    penalty = _q(proof['penalty'])
    _check(penalty >= 0 and (data.cap is not None or not penalty), 'invalid shape multiplier')
    value = (data.cap or Q(0))*penalty
    cost = penalty + int(minimum)
    parts = []
    if k is not None:
        parts.append((Q(sign, comb(data.t, k)), _row(data.t, k)))
    for key, raw in proof['coef'].items():
        s, a = _int(key), _q(raw)
        _check(s in data.span, 'coefficient for unreported budget')
        value += a*data.span[s][int(a >= 0)]
        parts.append((-a/comb(data.t, s), _row(data.t, s)))
    den = lcm(cost.denominator, *(a.denominator for a, row in parts))
    r = [0]*data.t
    for a, row in parts:
        w = int(a*den)
        r = [v+w*x for v, x in zip(r, row)]
    # Transfer positive residual weight to an earlier rank. At edge i,
    # h*(x[i+1]-x[i]) <= cost*positive_part(x[i+1]-x[i]).
    # With monotonicity alone every nonnegative transfer is valid.
    total = flow = 0
    limit = int(cost*den)
    for i in range(data.t-1, 0, -1):
        v = max(0, r[i]+flow)
        flow = v if data.cap == 0 else min(v, limit)
        total += v-flow
    return value + Q(total+max(0, r[0]+flow), den)


def _failure(data, cert):
    bound = _dual(data, cert)
    _check(bound < 0, 'missing strict infeasibility certificate')
    norm = sum(abs(_q(v)) for v in cert['coef'].values())
    return dict(**data.meta, status='infeasible', minimum=None, bounds={}, dual=cert,
                relaxation_lower=str(-bound/norm))


def _check_failure(data, proof):
    _check(proof == _failure(data, proof['dual']), 'invalid infeasibility report')


def diagnose(t, span):
    """Exact minimum upward variation compatible with the observation intervals."""
    data = _Inputs(t, span, None)
    lp = _Simplex(data)
    cert = lp.phase_one()
    if cert is not None:
        return _failure(data, cert)
    cert = lp.optimize('minimum')
    profile = lp.profile()
    result = dict(**data.meta, status='feasible', minimum=str(_var(profile)), dual=cert,
                  profile=_encode(profile))
    verify_diagnosis(t, span, result)
    return result


def verify_diagnosis(t, span, proof):
    """Rational minimum, or None for mutually inconsistent observations."""
    data = _Inputs(t, span, None)
    if proof['status'] == 'infeasible':
        _check_failure(data, proof)
        return None
    _check(proof['status'] == 'feasible' and all(proof[k] == v for k, v in data.meta.items()),
           'inconsistent diagnosis')
    value = _var(_decode(data, proof['profile']))
    _check(value == _q(proof['minimum']) == -_dual(data, proof['dual'], minimum=True),
           'minimum does not match certificates')
    return value


def _targets(t, targets):
    ks = list(range(2, t+1)) if targets is None else list(map(_int, targets))
    _check(ks and len(set(ks)) == len(ks) and all(1 <= k <= t for k in ks),
           'empty, invalid or repeated targets')
    return ks


def intervals(t, span, cap=0, targets=None):
    """Sharp attainable target intervals and JSON-safe certificates, default k=2..t."""
    data = _Inputs(t, span, cap)
    ks = _targets(data.t, targets)
    lp = _Simplex(data)
    failure = lp.phase_one()
    if failure is not None:
        return _failure(data, failure)
    bounds = {str(k): [None, None] for k in ks}
    proofs = {str(k): [None, None] for k in ks}
    unique = {}
    # Warm-start from the preceding target's basis. The reported order is independent.
    for j, sign in enumerate((-1, 1)):
        for k in sorted(ks, reverse=bool(j)):
            if k in data.span and data.span[k][0] == data.span[k][1]:
                dual = dict(coef={str(k): str(sign)}, penalty='0')
            else:
                dual = lp.optimize('target', k, sign)
            profile = lp.profile()
            value = _number(profile, k)
            bounds[str(k)][j] = str(value)
            proofs[str(k)][j] = dict(profile=unique.setdefault(profile, len(unique)), **dual)
    return dict(**data.meta, status='feasible', targets=ks, bounds=bounds, proofs=proofs,
                profiles=[_encode(p) for p in unique])


def verify(t, span, cap, proof):
    """Return {k:(Fraction low, Fraction high)} or {} for certified infeasibility."""
    data = _Inputs(t, span, cap)
    if proof['status'] == 'infeasible':
        _check_failure(data, proof)
        return {}
    _check(proof['status'] == 'feasible' and all(proof[k] == v for k, v in data.meta.items()),
           'inconsistent interval report')
    ks = list(map(_int, proof['targets']))
    _check(ks and len(set(ks)) == len(ks) and all(1 <= k <= data.t for k in ks), 'bad targets')
    _check(set(map(str, ks)) == set(proof['bounds']) == set(proof['proofs']), 'missing target')
    profiles = [_decode(data, p) for p in proof['profiles']]
    result = {}
    for k in ks:
        row, certs = proof['bounds'][str(k)], proof['proofs'][str(k)]
        _check(len(row) == len(certs) == 2, 'missing endpoint')
        result[k] = tuple(map(_q, row))
        for value, cert, sign in zip(result[k], certs, (-1, 1)):
            j = _int(cert['profile'])
            _check(0 <= j < len(profiles), 'missing primal witness')
            _check(_number(profiles[j], k) == value, 'unattained endpoint')
            _check(sign*value == _dual(data, cert, k, sign), 'dual bound differs from endpoint')
        _check(result[k][0] <= result[k][1], 'reversed interval')
    return result


def _moments(t, f1, f2):
    t, f1, f2 = _int(t), _q(f1), _q(f2)
    _check(t >= 2 and 0 <= f1 <= 1 and 0 <= f2 <= 1, 'invalid exact reports')
    m = t*f1
    return t, m, (2*t-1)*m-t*(t-1)*f2


def monotone_moments(t, f1, f2, targets=None):
    """Closed forms for all budgets under monotonicity and exact F1,F2.

    Returns {k: (Fraction lo, Fraction hi)}, or {} if incompatible.
    A single feasible profile attains all lower endpoints simultaneously.
    A second profile attains all upper endpoints simultaneously.
    """
    t, m, z = _moments(t, f1, f2)
    ks = _targets(t, targets)
    a = int(m)
    if not (2*a+1)*m-a*(a+1) <= z <= t*m:
        return {}

    def lower(mean, second):
        if mean == 0:
            return {0: Q(1)}
        # At a knot use the interval ending there, including the case z = t*m.
        h = max(1, -(-second//mean)-1)
        left = ((h+1)*mean-second)/h
        right = (second-h*mean)/(h+1)
        return {0: 1-left-right, h: left, h+1: right}

    low = lower(m, z)
    high = {t-j: p for j, p in lower(t-m, t*t-2*t*m+z).items()}

    def accuracy(k, law):
        return 1-sum(p*comb(t-j, k) for j, p in law.items())/comb(t, k)

    return {k: (accuracy(k, low), accuracy(k, high)) for k in ks}


def full_list(t, f1, f2, cap=0):
    """Exact O(t) characterization for F_t from F1,F2 with any variation cap.

    Returns (Fraction lo, Fraction hi) or None for incompatibility.
    See shape.md for witnesses by packing the earliest or latest tail ranks.
    """
    t, m, z = _moments(t, f1, f2)
    d = Q(1) if cap is None else min(Q(1), _q(cap))
    _check(d >= 0, 'negative upward variation')
    n = t-1

    def slacks(u):
        # Each expression is affine in u and must be nonnegative.
        r = m-u
        yield r
        center = u+(n+2)*r-z
        yield center+d*(n*n//4)
        for q in (Q(1), u+d):
            # Satisfy both possible upper cutoffs, equivalent to their minimum.
            yield n*q-r
            for h in range(n+1):
                yield z-u-(2*h+3)*r+h*(h+1)*q
            for j in range((n+1)//2):
                intercept = center+d*j*(j+1)
                slope = n-2*j-1
                yield intercept+slope*r
                yield intercept+slope*(n*q-r)

    lo, hi = Q(0), Q(1)
    for a, b in zip(slacks(Q(0)), slacks(Q(1))):
        if a < 0 and b < 0:
            return None
        if a < 0:
            lo = max(lo, a/(a-b))
        if b < 0:
            hi = min(hi, a/(a-b))
        if lo > hi:
            return None
    return lo, hi
