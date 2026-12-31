"""Prove optimal node placements, including equality cases. See ten.md.

Replay with python3 -B -m rank2.ten_exact --verify FILE.json.gz
Only the search needs NumPy and SciPy.
"""
from fractions import Fraction as Q
from math import comb, lcm
from pathlib import Path
from bisect import bisect_left
import argparse
import gzip
import json
import os

from rank2.ten import Checker, initial, read, require, rows


def predictor_error(t, nodes, noise, k, coef):
    """Centered affine predictor. Compute its deterministic error exactly."""
    allowed = {'1', *map(str, nodes)}
    require(set(coef) <= allowed, 'unobserved predictor input')
    parts = [(Q(1, comb(t, k)), k)]
    price = Q(0)
    for key, value in coef.items():
        s, c = int(key), Q(value)
        parts.append((-c/comb(t, s), s))
        if s != 1:
            price += noise*abs(c)
    den = lcm(*(a.denominator for a, _ in parts))
    residual = [0]*t
    for a, s in parts:
        scale = int(a*den)
        residual = [v+scale*y for v, y in zip(residual, rows(t)[s])]
    return price+Q(sum(map(abs, residual)), 2*den)


class OptimumChecker(Checker):
    """Require a matching lower bound in every leaf, counting tied boxes."""
    def __init__(self, t, m, noise, upper):
        require(noise < upper < Q(1, 2), 'expected a nontrivial optimum above noise')
        # Base replay uses a strict comparison. The binding test here is >= upper.
        super().__init__(t, m, noise, (noise+upper)/2)
        self.upper = upper
        self.equal = []
        self.next = Q(1, 2)

    def leaf(self, box, *rest):
        prev = self.worst_lower
        self.worst_lower = Q(1, 2)
        super().leaf(box, *rest)
        lower = self.worst_lower
        require(lower >= self.upper, 'gap between upper and lower certificates')
        if lower == self.upper:
            self.equal.append(box)
        else:
            self.next = min(self.next, lower)
        self.worst_lower = min(prev, lower)


def verify_optimum(record):
    """Verify a placement using only exact arithmetic. No shape LP required."""
    t, m, eps = record['t'], record['m'], Q(record['noise'])
    nodes = record['nodes']
    require(len(nodes) == m and sorted(set(nodes)) == nodes and
            all(type(s) is int and 2 <= s <= t for s in nodes), 'invalid placement')
    predictors = record['coef']
    require(set(predictors) == set(map(str, range(2, t+1))), 'incomplete upper certificate')
    errors = {k: predictor_error(t, nodes, eps, k, predictors[str(k)]) for k in range(2, t+1)}
    upper = max(errors.values())
    require(str(upper) == record['radius'], 'wrong claimed optimum')
    checker = OptimumChecker(t, m, eps, upper)
    report = checker.run(record['tree'])
    require(Q(report['lower']) == upper, 'missing binding leaf')
    require(any(all(a <= v <= b for a, v, b in zip(left, nodes, right))
                for left, right in checker.equal), 'optimum outside binding leaves')
    unique = checker.equal == [(tuple(nodes), tuple(nodes))]
    return dict(t=t, m=m, noise=str(eps), radius=str(upper), percentage_points=100*float(upper),
                worst=[k for k, val in errors.items() if val == upper], nodes=nodes,
                unique_certified=unique, binding_leaves=len(checker.equal),
                other_boxes_lower_pp=100*float(checker.next), **checker.stats)


def exact_design(t, nodes, noise):
    """Rank-profile LP at the all-half transcript. Also extract exact predictors."""
    from rank2.shape import intervals, verify
    p = Q(1, 2)
    span = {1: (p, p), **{s: (p-noise, p+noise) for s in nodes}}
    data = intervals(t, span, cap=None)
    bounds = verify(t, span, None, data)
    require(all(lo+hi == 1 for lo, hi in bounds.values()), 'broken central symmetry')
    value, k = max((hi-p, k) for k, (lo, hi) in bounds.items())
    require(k not in nodes and value > noise, 'optimum at the noise floor')
    proofs = data['proofs']
    coef = {key: pair[1]['coef'] for key, pair in proofs.items()}
    den, numerators = data['profiles'][proofs[str(k)][1]['profile']]
    den = int(den)
    # shape.py uses descending rank order. ten.py uses ascending rank order.
    h = [2*den, [2*int(v)-den for v in reversed(numerators)]]
    return value, coef, [bisect_left(nodes, k), k, [], 0, h]


class ExactLeaf(Exception):
    pass


def create(t, m, eps, threshold, verbose):
    from rank2.ten_search import Search

    class ExactSearch(Search):
        best = None

        def terminal(self, box):
            sites = box[0]
            value, _, leaf = exact_design(self.t, sites, self.noise)
            self.report(('exact', sites, 100*float(value)))
            if self.best is None or (value, sites) < self.best:
                self.best = value, sites
                # Existing cached cuts remain valid if the threshold decreases.
                self.target = min(self.target, value)
            raise ExactLeaf(leaf)

        def prune(self, box):
            try:
                return super().prune(box)
            except ExactLeaf as exc:
                return exc.args[0]

    return ExactSearch(t, m, eps, threshold, verbose)


def worker_init(params):
    global _worker
    _worker = create(*params)


def worker_run(box):
    return _worker.solve(box), _worker.best


def generate(t, m, seed, workers, depth, verbose):
    from rank2.ten_search import assemble
    noise = Q(1, 20000)
    seed = tuple(seed)
    require(len(seed) == m and sorted(set(seed)) == list(seed) and 2 <= min(seed) <= max(seed) <= t,
            'invalid seed')
    upper, coef, _ = exact_design(t, seed, noise)
    params = t, m, noise, upper, verbose
    search = create(*params)
    search.report(('initial upper pp', 100*float(upper), seed))
    candidates = [(upper, seed)]
    if workers <= 1:
        tree = search.solve(initial(t, m))
    else:
        import multiprocessing as mp
        work = []
        tree = search.solve(initial(t, m), depth, work)
        search.report(('subtrees', len(work)))
        if work:
            with mp.get_context('spawn').Pool(workers, worker_init, (params,)) as pool:
                results = pool.map(worker_run, work, chunksize=1)
            tree = assemble(tree, [branch for branch, _ in results])
            candidates.extend(best for _, best in results if best is not None)
    if search.best is not None:
        candidates.append(search.best)
    value, nodes = min(candidates)
    if nodes != seed:
        value, coef, _ = exact_design(t, nodes, noise)
    return dict(t=t, m=m, noise=str(noise), radius=str(value), nodes=list(nodes),
                coef=coef, tree=tree)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', nargs='+')
    parser.add_argument('--t', type=int, default=64)
    parser.add_argument('--m', type=int, nargs='+', default=[10, 11])
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--verbose', type=int, default=1000)
    args = parser.parse_args()
    if args.verify:
        for path in args.verify:
            print(Path(path).name, verify_optimum(read(path)), flush=True)
        return
    for m in args.m:
        seed_file = Path(f'rank2/evidence/reporting/exchange_{args.t}_{m}.json')
        inputs = read(seed_file)['exchange'][0]['inputs']
        seed = sorted(int(s) for s in inputs if s != '1')
        result = generate(args.t, m, seed, args.workers, args.depth, args.verbose)
        path = Path(os.environ['RANK_PRIVATE'])/f'optimum_{args.t}_{m}.json.gz'
        with gzip.open(path, 'wt', compresslevel=5) as f:
            json.dump(result, f, separators=(',', ':'))
        print(path, path.stat().st_size, verify_optimum(read(path)), flush=True)


if __name__ == '__main__':
    main()
