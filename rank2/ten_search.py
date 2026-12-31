"""Search ordered grid boxes with proof-producing lower bounds, see ten.md."""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
from time import monotonic
import argparse
import gzip
import json
import os

import numpy as np
from scipy.optimize import linprog

from rank2.ten import (Checker, cover, gap, initial, kernel, nearest, perturb, radius,
                       rows, simple, split, verify, read)
from math import comb


class Found(Exception):
    pass


def quantized(v):
    den = 10**13
    a = [int(round(x*den)) for x in v]
    a[min(range(len(a)), key=lambda j: abs(a[j]))] -= sum(a)
    return [den, a]


class Search:
    def __init__(self, t, m, noise, target, verbose=0):
        self.t, self.m, self.noise, self.target = t, m, noise, target
        self.verbose = verbose
        self.W = np.array([np.zeros(t)]+[np.asarray(rows(t)[s], dtype=float)/float(comb(t, s))
                                         for s in range(1, t+1)])
        self.start = monotonic()
        self.count = dict(box=0, lp=0, leaf=0, full=0, numeric=0)
        self.same = lru_cache(maxsize=50000)(self._same)
        self.bare = lru_cache(maxsize=4096)(self._bare)
        self.mix = lru_cache(maxsize=4096)(self._mix)
        self.check = Checker(t, m, noise, target)
        self.preferred = [int(x) for x in np.rint(2+np.arange(m)+(t-m-1)*np.linspace(0, 1, m)**2)]
        if t == 64 and m == 10:
            self.preferred = [2, 3, 5, 7, 12, 19, 29, 42, 54, 63]
        self.spacing = [(b-a)/2 for a, b in zip([1]+self.preferred, self.preferred[1:]+[t+1])]

    def report(self, msg):
        print('search', os.getpid(), round(monotonic()-self.start, 3), self.count, msg, flush=True)

    def lp(self, c, eq, A=None, b=None, bounds=(-.5, .5)):
        self.count['lp'] += 1
        for method in ('highs-ds', 'highs-ipm'):
            z = linprog(c, A_ub=A, b_ub=b, A_eq=eq, b_eq=np.zeros(len(eq)), bounds=bounds,
                        method=method, options={'primal_feasibility_tolerance': 1e-9,
                                                 'dual_feasibility_tolerance': 1e-9})
            if z.success:
                return z
        self.count['numeric'] += 1
        return None

    def _bare(self, nodes):
        # A noiseless optimum simultaneously exposes all omitted rows with
        # alternating signs. Any exact null vector works for the proof.
        t = self.t
        eq = (1,)+nodes
        jumps = np.zeros(t+1, dtype=np.int32)
        jumps[list(eq)] = 1
        obj = ((1-2*(jumps.cumsum() % 2))*(1-jumps)) @ self.W
        r = self.lp(obj, self.W[list(eq)])
        if r is None:
            return None
        x = r.x
        # Pick a full-rank column basis. Pascal minors are positive exactly
        # when the jth ordered column can support the jth ordered equation.
        rc = np.abs(r.lower.marginals+r.upper.marginals)
        order = sorted(range(t), key=lambda j: (abs(x[j]) >= .5-1e-8, rc[j], abs(x[j]), -j))
        basis = []
        for v in order:
            trial = sorted(basis+[v])
            if all(j >= s-1 for j, s in zip(trial, eq)):
                basis = trial
                if len(basis) == len(eq):
                    break
        signs = sum(1 << j for j in range(t) if x[j] > 0)
        z = kernel(t, nodes, basis, signs)
        vals, den = z
        y = np.array([float(Q(a, den)) for a in vals])
        return np.abs(self.W @ y), z, basis, signs

    def _mix(self, l, r, k):
        # Find a perturbation that works at every position outside this gap.
        # For t' = 1/(1-2||h||_inf), minimize t'*(delta-w_k h).
        # Use the variables (t'h, t'-1) and a harmless finite cap on t'.
        t, W, eps = self.t, self.W, float(self.noise)
        A = np.vstack((W[2:l+1], W[r:]))
        G = np.vstack((A, -A))
        H = np.vstack((np.eye(t), -np.eye(t)))
        B = np.vstack((np.column_stack((G, np.full(len(G), -eps))),
                       np.column_stack((H, np.full(len(H), -.5)))))
        rhs = np.r_[np.full(len(G), eps), np.zeros(len(H))]
        z = self.lp(np.r_[-W[k], float(self.target)], np.r_[W[1], 0.][None],
                    B, rhs, [(None, None)]*t+[(0, 10000)])
        if z is not None:
            return quantized(z.x[:-1]/(1+z.x[-1]))
        return None

    def _same(self, nodes, i):
        # All tests cached here depend only on the nearest positions and gap.
        l = nodes[i-1] if i else 1
        r = nodes[i] if i < self.m else self.t+1
        if l+1 >= r:
            return None
        bare = self.bare(nodes)
        if bare is None:
            return None
        ys, z, basis, signs = bare
        k = int(np.argmax(ys[l+1:r]))+l+1
        base = radius(self.t, k, z)
        if simple(self.t, k, self.noise, base) > self.target:
            return [i, k, basis, signs, None]
        # For large gaps a broad noisy comparison can certify even a cluster
        # of knots with almost no exact information loss.
        if base*2 >= self.target or r-l > max(1, (l+r)/9):
            s = tuple(range(2, l+1))+tuple(range(r, self.t+1))
            for hkey in dict.fromkeys((k, (l+r)//2)):
                h = self.mix(l, r, hkey)
                if h is None:
                    continue
                exact = radius(self.t, hkey, z)
                if perturb(self.t, s, self.noise, h, hkey, exact) > self.target:
                    return [i, hkey, basis, signs, h]
        return None

    def cut(self, box, i):
        l, r = gap(self.t, box, i)
        if l+1 >= r:
            return None
        return self.same(nearest(box, i), i)

    def direct(self, box, strong=False):
        # A witness for the union of allowed positions excludes the entire box.
        t, W = self.t, self.W
        subject = cover(box)
        A = W[list(subject)]
        G = np.vstack((A, -A))
        rhs = np.full(len(G), float(self.noise))
        self.count['full'] += int(strong)
        gaps = []
        for i in range(self.m+1):
            l, r = gap(t, box, i)
            if l+1 >= r:
                continue
            for k in range(l+1, r) if strong else [(l+r)//2]:
                gaps.append(((r-l)/(l+r)**.5 if r <= t else 2*(r-l)/(l+r)**.5, i, k))
        # High-error targets near the exchange design first.
        first = [9, 35, 59, 4, 15, 24, 48, 64, 6] if t == 64 and self.m == 10 else []
        gaps.sort(key=lambda g: (first.index(g[2]) if g[2] in first else 100, -g[0]))
        for _, i, k in gaps:
            z = self.lp(-W[k], W[1:2], G, rhs)
            if z is None or -z.fun < float(self.target)-1e-8:
                continue
            h = quantized(z.x)
            if perturb(t, subject, self.noise, h, k) > self.target:
                return [i, k, [], 0, h]
        return None

    def terminal(self, box):
        from rank2.short_table import design
        from rank2.short_table import verify as verify_upper
        nodes = list(box[0])
        self.report(('checking upper', nodes))
        cert = design(self.t, nodes, grid=False)
        assert self.noise == Q(1, 20000)
        high = max(Q(row['certificate']) for row in cert['predictors'])
        if high <= self.target:
            p = Path(os.environ['RANK_PRIVATE'])/f'ten_upper_{self.t}_{self.m}.json'
            p.write_text(json.dumps({'exchange': [cert]}))
            verify_upper(p)
            raise Found((str(p), str(high), nodes))
        raise ArithmeticError(('unresolved boundary, tighten LP tolerances', nodes, high))

    def prune(self, box):
        # Test every currently mandatory gap first.
        a, b = box
        gaps = [gap(self.t, box, i) for i in range(self.m+1)]
        for i in sorted(range(self.m+1), key=lambda j: -(gaps[j][1]-gaps[j][0])/sum(gaps[j])**.5):
            leaf = self.cut(box, i)
            if leaf is not None:
                return leaf
        if a == b:
            leaf = self.direct(box, True)
            if leaf is None:
                self.terminal(box)
            return leaf
        return None

    def step(self, box, before):
        # Tighten the endpoints by testing the immediate exterior gaps. If the
        # point cut works, grow geometrically and then bisect for a larger cut.
        a, b = box
        order = list(range(self.m)) if before else list(reversed(range(self.m)))
        for i in order:
            if a[i] == b[i]:
                continue
            def trial(d):
                v = b[i]-d if before else a[i]+d-1
                child = split(box, i, v)[int(before)]
                return self.cut(child, i if before else i+1)
            leaf = trial(1)
            if leaf is None:
                continue
            lo = 1
            hi = b[i]-a[i]+1
            while lo+1 < hi:
                mid = min(2*lo, (lo+hi)//2)
                bigger = trial(mid)
                if bigger is None:
                    hi = mid
                else:
                    lo, leaf = mid, bigger
            v = b[i]-lo if before else a[i]+lo-1
            return i, v, before, leaf
        return None

    def branch(self, box):
        a, b = box
        # Favor the largest interval in units of local knot spacing.
        i = max(range(self.m), key=lambda j: (b[j]-a[j])/self.spacing[j])
        v = (a[i]+b[i])//2
        return i, v

    def solve(self, box, depth=0, frontier=None):
        # 'frontier' holds unresolved boxes when splitting work across CPUs.
        self.count['box'] += 1
        if self.verbose and self.count['box'] % self.verbose == 0:
            self.report(('box', box))
        leaf = self.prune(box)
        if leaf is not None:
            self.count['leaf'] += 1
            return leaf
        for before in (True, False):
            cut = self.step(box, before)
            if cut:
                i, v, side, leaf = cut
                self.count['leaf'] += 1
                left, right = split(box, i, v)
                other = self.solve(left if side else right, depth, frontier)
                return [i, v, other, leaf] if side else [i, v, leaf, other]
        a, b = box
        if sum(j-i for i, j in zip(a, b)) <= 4:
            leaf = self.direct(box)
            if leaf:
                self.count['leaf'] += 1
                return leaf
        if frontier is not None and depth <= 0:
            frontier.append(box)
            return len(frontier)-1
        i, v = self.branch(box)
        left, right = split(box, i, v)
        if self.verbose and depth > 0:
            self.report(('branch', depth, i, v, box))
        return [i, v, self.solve(left, depth-1, frontier), self.solve(right, depth-1, frontier)]


def worker_init(params):
    global _worker
    _worker = Search(*params)


def worker_run(box):
    return _worker.solve(box)


def assemble(tree, branches):
    if isinstance(tree, int):
        return branches[tree]
    if len(tree) == 5:
        return tree
    i, v, a, b = tree
    return [i, v, assemble(a, branches), assemble(b, branches)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--t', type=int, default=64)
    parser.add_argument('--m', type=int, default=10)
    parser.add_argument('--target', type=Q, default=Q(1, 2000))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--verbose', type=int, default=1000)
    args = parser.parse_args()
    params = (args.t, args.m, Q(1, 20000), args.target, args.verbose)
    search = Search(*params)
    root = initial(args.t, args.m)
    path = Path(os.environ['RANK_PRIVATE'])/f'ten_{args.t}_{args.m}.json.gz'
    try:
        if args.workers <= 1:
            tree = search.solve(root)
        else:
            import multiprocessing as mp
            work = []
            tree = search.solve(root, args.depth, work)
            search.report(('subtrees', len(work), work[:4]))
            if work:
                with mp.get_context('spawn').Pool(args.workers, worker_init, (params,)) as pool:
                    results = pool.map(worker_run, work, chunksize=1)
                tree = assemble(tree, results)
    except Found as exc:
        search.report(('upper certified', exc.args))
        return
    search.report('lower search complete')
    result = dict(t=args.t, m=args.m, noise=str(search.noise), target=str(search.target), tree=tree)
    with gzip.open(path, 'wt', compresslevel=5) as f:
        json.dump(result, f, separators=(',', ':'))
    print(path, path.stat().st_size, verify(read(path)), flush=True)


if __name__ == '__main__':
    main()
