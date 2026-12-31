"""One-direction WMT26 Task 2 screen PDP on supplied intact machine triples.

No data loaders. See screen_pdp.md for adaptation, upstream revision and
caller-side eligibility. Values are correlations on [-1, 1], high is good.
"""
from collections import Counter, defaultdict
from itertools import combinations
import math

import numpy as np


REVISION = "0b6f642da304f05cf0bf6c04f041a71bef7c0bf9"
PAIR_A = (0, 0, 1)
PAIR_B = (1, 2, 2)


def _numeric(z):
    if np.ma.isMaskedArray(z) and np.ma.getmaskarray(z).any():
        raise ValueError("masked entries require an upstream eligibility decision")
    a = np.asarray(z)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("require finite numeric inputs")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("unsupported numeric range")
    return a


def _arrays(x, y):
    v, h = _numeric(x), _numeric(y)
    if (v.ndim != 3 or v.shape[1] != 3 or min(v.shape) < 1 or h.shape != v.shape[:2]
            or np.any((h < 0) | (h > 100))):
        raise ValueError("expected scores [screens,3,judges] and cESA [screens,3] in [0,100]")
    return v, h


def _keys(z):
    if np.ma.isMaskedArray(z) and np.ma.getmaskarray(z).any():
        raise ValueError("missing identifier")
    v = np.asarray(z, dtype=object)
    if not (all(isinstance(s, str) and s.strip() for s in v.flat) or
            all(isinstance(s, (int, np.integer)) and not isinstance(s, (bool, np.bool_))
                for s in v.flat)):
        raise ValueError("identifiers must be nonempty strings or integer codes")
    return v


def _index(sys, ids, n=None):
    """Map a canonical (item,A,B) to aligned index pairs in flattened screen order."""
    names, items = _keys(sys), _keys(ids)
    if (items.ndim != 1 or not items.size or names.shape != (items.size, 3)
            or (n is not None and n != items.size)):
        raise ValueError("expected item IDs [screens] and system names [screens,3]")
    cells = defaultdict(list)
    pairs = defaultdict(list)
    for i, (item, row) in enumerate(zip(items, names)):
        if len(set(row)) != 3:
            raise ValueError("a screen must contain three distinct systems")
        pos = {key: 3*i + j for j, key in enumerate(row)}
        for key in pos:
            cells[item, key].append(pos[key])
        for a,b in combinations(sorted(pos), 2):
            pairs[item, a, b].append((pos[a], pos[b]))
    return items, cells, pairs


def support(sys, ids):
    """Aggregate counts before and after repeat pooling. No predictions needed."""
    items, cells, pairs = _index(sys, ids)
    c = Counter(map(len, pairs.values()))
    return dict(screens=len(items), items=len(set(items)), item_systems=len(cells),
                repeated_item_systems=sum(len(v)>1 for v in cells.values()),
                pair_occurrences=3*len(items), distinct_pairs=len(pairs),
                ordered_differences=2*len(pairs), repeated_pairs=len(pairs)-c[1],
                extra_pair_screens=3*len(items)-len(pairs),
                multiplicity={str(k): c[k] for k in sorted(c)})


def _scales(values):
    """One population SD per judge over distinct supported item-system scores."""
    out = []
    for j, col in enumerate(values.T):
        if np.all(col == col[0]):
            raise ValueError(f"globally constant evaluator at column {j}")
        mu = math.fsum(col)/len(col)
        sd = math.sqrt(math.fsum((float(x)-mu)**2 for x in col)/len(col))
        if sd <= 0 or not math.isfinite(sd):
            raise ValueError(f"degenerate evaluator scale at column {j}")
        out.append(sd)
    return np.asarray(out)


def _ratio(dot, xx, yy):
    den = np.sqrt(xx*yy)
    if not np.isfinite(den).all() or not np.isfinite(dot).all():
        raise ValueError("nonfinite PDP accumulation")
    z = np.divide(dot, den, out=np.zeros_like(dot), where=den>0)
    if not np.isfinite(z).all() or (np.abs(z)>1+1.e-12).any():
        raise ValueError("invalid PDP correlation")
    return np.clip(z, -1, 1)


def pdp(x, y, sys, ids, *, ordered=False):
    """Official segment formula on the caller's restricted support, per direction.

    x[S,3,J] must be pointwise. Repeated (item,system) scores must be identical.
    y[S,3] may change across contexts. sys[S,3] names the three systems in
    the aligned display order. ids[S] names the source item, not the screen,
    document, rater or normalized source text. Pre-filter upstream. All item-
    pairs have equal total weight regardless of repeat count. Returns [J].

    The organizers' primary direct-submission route accumulates one orientation
    as an uncentered normalized dot product. ordered=True duplicates both signs
    as in their other directions. The two options agree up to roundoff.
    """
    v,h = _arrays(x,y)
    items, cells, pairs = _index(sys,ids,len(v))
    flat = v.reshape(-1,v.shape[-1])
    for positions in cells.values():
        if len(positions)>1 and not np.all(flat[positions[1:]] == flat[positions[0]]):
            raise ValueError("inconsistent scores for a repeated item-system")
    scales = _scales(flat[[cells[key][0] for key in sorted(cells)]])
    index = {item:i for i,item in enumerate(sorted(set(items)))}
    num = np.zeros((len(scales), len(index)))
    norm = np.zeros_like(num)
    human = []
    grades = h.ravel()
    for key in sorted(pairs):
        observations = pairs[key]
        n = len(observations)
        ha = math.fsum(grades[i] for i,_ in observations)/n
        hb = math.fsum(grades[j] for _,j in observations)/n
        gap = ha-hb
        i,j = observations[0]
        d = (flat[i]-flat[j])/scales
        # Reversing orientation negates both gaps, preserving each product.
        for _ in range(2 if ordered else 1):
            num[:,index[key[0]]] += gap*d
            norm[:,index[key[0]]] += d*d
            human.append(gap*gap)
    return _ratio(num.sum(axis=1),norm.sum(axis=1),math.fsum(human))


def occurrence_pdp(x, y, weights=None):
    """Unpooled adaptation on complete screens with equal mass on each of 3 pairs.

    Positive screen weights are normalized to sum to one. The scores may
    depend on the third alternative here. A zero difference norm returns 0.
    Unlike pdp(), this diagnostic also allows wholly constant columns.
    """
    v,h = _arrays(x,y)
    w = np.ones(len(v)) if weights is None else _numeric(weights)
    if w.shape != (len(v),) or not (w>0).all():
        raise ValueError("expected one positive finite weight per screen")
    w = w / w.max()
    w = w / w.sum()
    dx = v[:,PAIR_A,:]-v[:,PAIR_B,:]
    dy = h[:,PAIR_A]-h[:,PAIR_B]
    # A single positive rescaling per judge and direction cancels in the ratio.
    scale = np.abs(dx).max(axis=(0,1))
    dx /= np.where(scale>0,scale,1.)
    wh = w[:,None]*dy
    dot = (wh[:,:,None]*dx).sum(axis=(0,1))
    xx = (w[:,None,None]*dx**2).sum(axis=(0,1))
    yy = (wh*dy).sum()
    return _ratio(dot,xx,yy)


def compare(x, y, sys, ids, weights=None, *, ordered=False):
    """Three [J] score vectors on identical history, without choosing a judge.

    'deduplicated' follows the WMT26 segment formula. 'occurrence' keeps all
    screen occurrences equally. 'weighted' keeps all occurrences with the
    specified screen weights, defaulting to equal. Only the last uses weights.
    """
    a = pdp(x,y,sys,ids,ordered=ordered)
    b = occurrence_pdp(x,y)
    c = b.copy() if weights is None else occurrence_pdp(x,y,weights)
    return dict(deduplicated=a, occurrence=b, weighted=c)


def choose(values, labels=None, *, atol=0.0):
    """Index of the largest score. Exact ties use the earliest provided ID.

    Supply unique string submission IDs to break ties lexicographically.
    Otherwise assume columns are already in tie priority order. Nonzero atol
    is a study adaptation in correlation units, applied once at the maximum.
    """
    v = _numeric(values)
    if v.ndim != 1 or not len(v) or not math.isfinite(atol) or atol<0:
        raise ValueError("expected one nonempty vector and a nonnegative tolerance")
    eligible = np.flatnonzero(v >= v.max()-atol)
    if labels is None:
        return int(eligible[0])
    if (len(labels)!=len(v) or len(set(labels))!=len(v)
            or not all(isinstance(k,str) and k for k in labels)):
        raise ValueError("supply unique string submission IDs in score order")
    return int(min(eligible, key=lambda j:labels[j]))
