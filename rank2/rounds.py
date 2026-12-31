"""Balanced rounds and search over relabelings of a fixed affine plane.

Position q*x + y is the point (x,y). A permutation maps each position to
its original generator index. For additive block payoffs use
    values[indices(schedule)].sum()
or divide by q*(q+1) for the mean. Both use the lexicographic rows of menus(q).
No data access or dependencies beyond NumPy and the Python standard library.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import chain, combinations, permutations
import math
import operator

import numpy as np


def _integer(value, name, minimum):
    if isinstance(value,(bool,np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        n = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer >= {minimum}") from None
    if n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return n


def _order(q):
    q = _integer(q,"q",1)
    if q not in (3,4,5):
        raise ValueError("supported field orders are 3, 4 and 5")
    return q


def menus(q):
    """All increasing q-tuples on range(q*q), in itertools.combinations order."""
    q = _order(q)
    n = math.comb(q*q,q)
    stream = chain.from_iterable(combinations(range(q*q),q))
    return np.fromiter(stream,dtype=np.intp,count=n*q).reshape(n,q)


def _line(q, slope, x, intercept):
    if q != 4:
        return (slope*x + intercept) % q
    # GF(4) = F2[u]/(u^2+u+1), encoded as bit 0 + bit 1 * u.
    # Shifting x multiplies by u. Reduce its quadratic term when present.
    ux = (x<<1) ^ (0b111 if x&2 else 0)
    return intercept ^ (x if slope&1 else 0) ^ (ux if slope&2 else 0)


@lru_cache(None)
def _base(q):
    blocks = [np.arange(q*q).reshape(q,q).tolist()]
    for m in range(q):
        blocks.append([[q*x + _line(q,m,x,b) for x in range(q)] for b in range(q)])
    result = np.array(blocks,dtype=np.intp)
    validate(result)
    return result


def rounds(q, permutation=None):
    """Return [q+1,q,q] original indices, sorted *within* each block.

    The first round consists of the vertical lines x=b. The remaining
    rounds have slopes m=0,...,q-1 in field order and blocks y=m*x+b
    in order b=0,...,q-1. permutation[q*x+y] labels that point.
    """
    q = _order(q)
    p = np.arange(q*q) if permutation is None else np.asarray(permutation)
    if (p.dtype.kind not in "iu" or p.shape != (q*q,) or
            not np.array_equal(np.sort(p),np.arange(q*q))):
        raise ValueError("permutation must contain each original index exactly once")
    return np.sort(p.astype(np.intp,copy=False)[_base(q)],axis=-1)


def validate(sched):
    """Return True for a valid schedule. Raise ValueError on a violated constraint."""
    a = np.asarray(sched)
    if a.ndim != 3 or a.dtype.kind not in "iu":
        raise ValueError("expected a three-dimensional array of integer indices")
    q = _order(a.shape[-1])
    t = q*q
    if a.shape != (q+1,q,q):
        raise ValueError("expected q+1 rounds of q blocks each containing q indices")
    if np.any(a[:,:,1:] <= a[:,:,:-1]):
        raise ValueError("block indices must be strictly increasing")
    if not np.all(np.sort(a.reshape(q+1,t),axis=1)==np.arange(t)):
        raise ValueError("each round must partition the original generators")
    a = a.astype(np.intp,copy=False)
    i,j = np.triu_indices(q,1)
    pair_codes = (a[:,:,i]*t+a[:,:,j]).ravel()
    if len(np.unique(pair_codes)) != math.comb(t,2):
        raise ValueError("each unordered pair must occur exactly once")
    return True


@lru_cache(None)
def _tables(q):
    """Lex rank by two mask lookups, at most 4096+8192 entries for q=5.

    For a sorted block a, the number of later combinations is
      sum_j C(t-1-a[j], q-j)  for j=0,...,q-1.
    Low-bit terms count j from the start of the block. High-bit terms
    count q-j from its end. Each half therefore depends only on its bits.
    """
    t = q*q
    cut = t//2

    def table(lo,hi,reverse):
        out = np.zeros(1<<(hi-lo),dtype=np.intp)
        for size in range(1,q+1):
            for part in combinations(range(lo,hi),size):
                key = sum(1<<(i-lo) for i in part)
                out[key] = sum(math.comb(t-1-i,size-j if reverse else q-j)
                               for j,i in enumerate(part))
        return out

    return cut,math.comb(t,q)-1-table(0,cut,False),table(cut,t,True)


def _rank(mask,tables):
    cut,left,right = tables
    return left[mask&((1<<cut)-1)] - right[mask>>cut]


def _bits(a):
    return np.left_shift(np.int32(1),np.asarray(a,dtype=np.int32))


def indices(schedule):
    """Return [q+1,q] row indices into menus(q) for the validated schedule."""
    validate(schedule)
    a = np.asarray(schedule)
    return _rank(np.bitwise_or.reduce(_bits(a),axis=-1),_tables(a.shape[-1]))


def random_schedules(q, seed, count=1):
    """Sample [count,q+1,q,q] by independent uniform point permutations.

    Sampling is with replacement. For a test-only sample use a separate
    seed from the optimization seed.
    """
    q = _order(q)
    rng = np.random.default_rng(_integer(seed,"seed",0))
    count = _integer(count,"count",1)
    return np.stack([rounds(q,rng.permutation(q*q)) for _ in range(count)])


@lru_cache(None)
def _three():
    """One representative per unordered block collection in the q=3 orbit.

    An affine change of coordinates uniquely puts labels 0 and 1 at (0,0)
    and (0,1), and the first label outside their line at (1,0). This label
    is either 2 (6! choices left) or 3 (label 2 at (0,2), 5! choices left).
    The line through any two points determines its third point, so fixing
    these three noncollinear points fixes all nine points. The 840 designs
    differ in block membership, ignoring round and block order.
    """
    reps = [(0,1,2,3,*tail) for tail in permutations(range(4,9))]
    reps.extend((0,1,a,2,*tail) for a,*tail in permutations(range(3,9)))
    labels = np.array(reps,dtype=np.intp)
    masks = np.bitwise_or.reduce(_bits(labels[:,_base(3)]),axis=-1)
    ids = _rank(masks,_tables(3)).reshape(len(labels),-1)
    return labels,ids


def exhaustive_three():
    """Return all 840 q=3 representatives, shape [840,4,3,3]."""
    return np.sort(_three()[0][:,_base(3)],axis=-1)


@lru_cache(None)
def _swaps(q):
    """For every position swap identify all blocks containing only one endpoint."""
    t = q*q
    lines = _base(q).reshape(-1,q)
    incidence = np.zeros((t,len(lines)),dtype=bool)
    incidence[lines,np.arange(len(lines))[:,None]] = True
    a,b = np.triu_indices(t,1)
    changes = incidence[a] ^ incidence[b]
    # Each endpoint lies on q+1 lines. Their unique common line is unchanged.
    if not np.all(changes.sum(1)==2*q):
        raise RuntimeError("invalid affine-plane incidence")
    affected = np.nonzero(changes)[1].reshape(len(a),2*q)
    return a,b,affected,lines,_tables(q)


def _gains(bits,v,geometry):
    """Vector of objective changes for all swaps in np.triu_indices order."""
    a,b,affected,lines,tables = geometry
    blocks = np.bitwise_or.reduce(bits[lines],axis=1)
    old = v[_rank(blocks,tables)]
    # Toggle the two endpoint labels on exactly the affected lines.
    altered = blocks[affected] ^ (bits[a]^bits[b])[:,None]
    new = v[_rank(altered,tables)]
    return np.sum(new-old[affected],axis=1)


def optimize(q, values, seed, nstarts=32, steps=24):
    """Search for high- and low-sum schedules on the same payoff vector.

    values[i] is the finite real payoff for the i-th row of menus(q).
    seed is a nonnegative integer. At q=3, all 840 designs are evaluated
    once regardless of the requested nstarts and steps. At q=4 and 5,
    nstarts >= 1 permutations are drawn with default_rng(seed), shared by
    both directions. Each trajectory takes at most steps >= 0 best-improving
    position swaps, testing all pairs per step. Exact gain ties prefer the
    lexicographically first swap. Changes within 64*q*eps times the payoff
    half-range are ignored to avoid cycles from summation error. Ties among
    final objective values prefer the earliest start.

    Result keys high and low are [q+1,q,q] integer schedules. high_value
    and low_value are sums over blocks. JSON-compatible meta gives the
    means, winning permutations, effort and stopping reasons. A step limit
    does not certify local optimality. For q=4 and q=5 no global optimum
    is guaranteed, even if the search terminates before its step limit.
    """
    q = _order(q)
    seed = _integer(seed,"seed",0)
    nstarts = _integer(nstarts,"nstarts",1)
    steps = _integer(steps,"steps",0)
    values = np.asarray(values)
    if values.dtype.kind not in "biuf" or values.shape != (math.comb(q*q,q),):
        raise ValueError("values must contain one real payoff per lexicographic menu")
    v = values.astype(np.float64,copy=False)
    blocks = q*(q+1)
    if not np.isfinite(v).all() or np.max(np.abs(v)) >= np.finfo(float).max/blocks:
        raise ValueError("payoffs must be finite and permit a finite float64 block sum")
    exact = q==3
    tol = 0. if exact else float((64*q*np.finfo(float).eps)*(.5*v.max()-.5*v.min()))
    meta = dict(q=q,seed=seed,exact=exact,method="enumeration" if exact else "best_improvement",
                nstarts=nstarts,steps=steps,blocks=blocks,gain_tolerance=tol,
                starts_evaluated=840 if exact else nstarts,swap_evaluations=0)
    result = {"meta":meta}

    def record(side,p,total,restart,initial,moves,stop):
        result[side] = rounds(q,p)
        result[side+"_value"] = float(total)
        meta[side] = dict(permutation=p.tolist(),mean=float(total/blocks),index=int(restart),
                          initial=float(initial),moves=int(moves),stop=stop)

    if exact:
        permutations3,rows = _three()
        totals = np.array([math.fsum(x) for x in v[rows]])
        for side,i in [("high",totals.argmax()),("low",totals.argmin())]:
            record(side,permutations3[i],totals[i],i,totals[i],0,"exhausted")
        return result

    geometry = _swaps(q)
    a,b,_,lines,tables = geometry
    rng = np.random.default_rng(seed)

    def total(bits):
        masks = np.bitwise_or.reduce(bits[lines],axis=1)
        return math.fsum(v[_rank(masks,tables)])

    def gains(bits):
        meta["swap_evaluations"] += len(a)
        return _gains(bits,v,geometry)

    for restart in range(nstarts):
        start = rng.permutation(q*q)
        bits0 = _bits(start)
        base_value = total(bits0)
        first = gains(bits0) if steps else None
        for side,direction in (("high",1),("low",-1)):
            p = start.copy()
            bits = bits0.copy()
            moves = 0
            stop = "step_limit"
            for k in range(steps):
                delta = first if k==0 else gains(bits)
                j = delta.argmax() if direction==1 else delta.argmin()
                if direction*delta[j] <= tol:
                    stop = "no_improving_swap"
                    break
                left,right = a[j],b[j]
                p[left],p[right] = p[right],p[left]
                bits[left],bits[right] = bits[right],bits[left]
                moves += 1
            score = total(bits)
            if side not in result or direction*(score-result[side+"_value"])>0:
                record(side,p,score,restart,base_value,moves,stop)
    return result
