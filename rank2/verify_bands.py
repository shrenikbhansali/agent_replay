"""Replay sparse ranking certificates with integers. Standalone packs use only the stdlib."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from math import comb, factorial, isfinite, lcm
import os
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def integer(x, lo, hi=None):
    require(type(x) is int and lo <= x and (hi is None or x <= hi), 'invalid integer')
    return x


def array(x, length=None):
    require(type(x) is list and (length is None or len(x) == length), 'invalid array')
    return x


def canonical(x):
    return json.dumps(x, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def parse(data):
    def unique(items):
        d = dict(items)
        require(len(d) == len(items), 'duplicate JSON key')
        return d
    return json.loads(data, object_pairs_hook=unique)


def claims(config, t, primary):
    """Canonical array of (public key, objective, budget, cap) tuples."""
    grid = {f'{k}_{h}': (k, h) for k in {primary, t}
            for h in {min(t // 2, i) for i in (1, 2, 4, 8, 16, 32)}}
    require(type(config) is dict and config.keys() == grid.keys(), 'configuration grid')
    out = []
    for key in sorted(grid):
        modes = config[key]
        require(type(modes) is dict and (not modes or set(modes) == {'order', 'leader'}),
                'missing objective')
        out.extend((key, mode, *grid[key]) for mode in sorted(modes))
    return out


def compile_witness(panel, public, cuts, primary=8):
    """Bind to original data and indexed cuts, then remove row and model identifiers."""
    require(type(public) is dict and set(public) == {'config', 'source'}
            and public['source'] == panel.fingerprint(), 'panel fingerprint')
    x = panel.cached()
    n, t, j = x.s.shape
    require(n > 0 and t >= 2 and j >= 2 and x.y.shape == x.same.shape == (n, t)
            and len(x.strata) == n and len(set(x.models)) == len(x.models) == j, 'panel shape')
    config = public['config']
    index = claims(config, t, primary)
    require(type(cuts) is dict and cuts.keys() == config.keys(), 'cuts grid')
    for key in config:
        require(type(cuts[key]) is dict and cuts[key].keys() == config[key].keys(), 'cuts modes')

    # Count copies of each weak order of grades separately for each model and stratum.
    hist = defaultdict(lambda: [Counter() for _ in range(j)])
    edits = defaultdict(Counter)
    rows = []
    for r in range(n):
        y, scores, roots = x.y[r].tolist(), x.s[r].tolist(), x.same[r].tolist()
        require(all(v in (0, 1) for v in y), 'nonbinary grade')
        group = (str(x.strata[r]), int(sum(y)))
        for i, z in enumerate(roots):
            require(type(z) is int and 0 <= z <= i and roots[z] == z
                    and scores[z] == scores[i], 'inconsistent cache')
        words = []
        for a in range(j):
            blocks = defaultdict(lambda: [0, 0])
            for label, slot in zip(y, scores):
                require(isfinite(slot[a]), 'nonfinite score')
                blocks[slot[a]][0 if label else 1] += 1
            word = tuple(tuple(blocks[v]) for v in sorted(blocks, reverse=True))
            hist[group][a][word] += 1
            words.append(word)
        rows.append((group, words))

    stripped = {key: {} for key in config}
    for q, (key, mode, _, _) in enumerate(index):
        certificate = config[key][mode]
        proof = cuts[key][mode]
        require(type(certificate) is dict and certificate.get('sha256') == digest(proof),
                'cuts digest')
        stripped[key][mode] = {k: v for k, v in certificate.items() if k != 'sha256'}
        for b, band in enumerate(array(proof, j)):
            for a, column in enumerate(array(band, j)):
                prev = -1
                for pair in array(column):
                    r, c = array(pair, 2)
                    integer(r, 0, n - 1)
                    integer(c, 1, t - 1)
                    require(r > prev, 'duplicate or unsorted row')
                    prev = r
                    group, words = rows[r]
                    edits[group, a, words[a]][q, b, c] += 1

    # Use the same anonymous permutation of the model axis in every group.
    groups = []
    for g, columns in hist.items():
        groups.append([[[[list(block) for block in word], count,
                         [[*move, m] for move, m in sorted(edits[g, a, word].items())]]
                        for word, count in sorted(column.items())]
                       for a, column in enumerate(columns)])
    groups.sort(key=lambda g: sorted(g))
    order = sorted(range(j), key=lambda a: [g[a] for g in groups])
    return dict(version=1, t=t, primary=primary, config=stripped,
                groups=[[g[a] for a in order] for g in groups])


@lru_cache(None)
def scale(t):
    return lcm(*range(1, t + 1))


@lru_cache(None)
def top_block(t, k, p, f, below):
    # Enumerate selected passes and failures in the highest occupied tie.
    total = 0
    for i in range(1, min(k, p) + 1):
        for h in range(min(k - i, f) + 1):
            ways = comb(p, i) * comb(f, h) * comb(below, k - i - h)
            total += ways * i * (scale(t) // (i + h))
    return total


@lru_cache(None)
def mass(t, k, word):
    below = total = 0
    for p, f in reversed(word):
        total += top_block(t, k, p, f, below)
        below += p + f
    return total


@lru_cache(None)
def rotate(word, c):
    """Return new weak order and doubled change in the full pass-fail grid sum."""
    t = sum(p + f for p, f in word)
    left = c
    for i, block in enumerate(word):
        left -= sum(block)
        if left <= 0:
            break
    require(0 < c < t and left == 0, 'cut splits tie or is trivial')
    u = i + 1
    # Construct ranks from scratch, then translate the smaller side across the other.
    size = len(word)
    old = [-r for r in range(size)]
    new = old.copy()
    if c <= t - c:
        new[:u] = [v - size for v in old[:u]]
    else:
        new[u:] = [v + size for v in old[u:]]
    require(sum(sum(word[r]) for r in range(size) if old[r] != new[r]) == min(c, t - c),
            'wrong changed-slot count')
    require(len(set(new)) == size, 'tie partition changed')
    rotated = tuple(word[r] for r in sorted(range(size), key=new.__getitem__, reverse=True))
    require(rotated == word[u:] + word[:u], 'invalid rotation')

    def credit(level, a, b):
        return 2 if level[a] > level[b] else int(level[a] == level[b])

    good = [(r, p) for r, (p, _) in enumerate(word) if p]
    bad = [(r, f) for r, (_, f) in enumerate(word) if f]
    require(good and bad, 'homogeneous edit')
    reference = None
    shift = 0
    for a, p in good:
        delta = [credit(new, a, b) - credit(old, a, b) for b, f in bad]
        if reference is None:
            reference = delta
        for v, ref, (_, f) in zip(delta, reference, bad):
            require(v - ref == delta[0] - reference[0], 'nonzero rectangle contrast')
            shift += p * f * v
    return rotated, shift


def maximum_total(costs):
    """Largest sum of cells or model-rows over bijective assignments."""
    dp = {0: 0}
    for row in costs:
        nxt = {}
        for mask, v in dp.items():
            for a, cost in enumerate(row):
                bit = 1 << a
                if not mask & bit:
                    nxt[mask | bit] = max(nxt.get(mask | bit, 0), v + cost)
        dp = nxt
    return dp[(1 << len(costs)) - 1]


def verify_pack(pack):
    """Check every claimed ranking witness. No panel, solver or floating score inputs."""
    require(type(pack) is dict and set(pack) == {'version', 't', 'primary', 'config', 'groups'},
            'pack schema')
    integer(pack['version'], 1, 1)
    t = integer(pack['t'], 2)
    primary = integer(pack['primary'], 1, t)
    index = claims(pack['config'], t, primary)
    groups = array(pack['groups'])
    require(groups, 'empty pack')
    j = len(array(groups[0]))
    require(j >= 2, 'need multiple models')
    base, changes, cells, rows = Counter(), Counter(), Counter(), Counter()
    budgets = {k for _, _, k, _ in index}
    n = 0
    for group in groups:
        counts, balance, positives = [0] * j, Counter(), set()
        for a, column in enumerate(array(group, j)):
            for record in array(column):
                blocks, copies, actions = array(record, 3)
                integer(copies, 1)
                counts[a] += copies
                for block in array(blocks):
                    p, f = array(block, 2)
                    require(integer(p, 0) + integer(f, 0) > 0, 'empty tie')
                word = tuple(map(tuple, blocks))
                require(sum(map(sum, word)) == t, 'wrong slate width')
                positives.add(sum(p for p, f in word))
                for k in budgets:
                    base[k, a] += copies * mass(t, k, word)
                used = Counter()
                for action in array(actions):
                    q, b, c, m = array(action, 4)
                    integer(q, 0, len(index) - 1)
                    integer(b, 0, j - 1)
                    integer(c, 1, t - 1)
                    integer(m, 1)
                    used[q, b] += m
                    require(used[q, b] <= copies, 'row reused')
                    _, _, k, cap = index[q]
                    cost = min(c, t - c)
                    require(cost <= cap, 'edit cap exceeded')
                    other, delta = rotate(word, c)
                    idx = (q, b, a)
                    balance[idx] += m * delta
                    changes[idx] += m * (mass(t, k, other) - mass(t, k, word))
                    cells[idx] += m * cost
                    rows[idx] += m
        require(counts[0] > 0 and len(set(counts)) == 1, 'unequal group sizes')
        require(len(positives) == 1, 'stratum mixes pass counts')
        require(not any(balance.values()), 'nonzero stratum shift')
        n += counts[0]

    results = {}
    for q, (key, mode, k, _) in enumerate(index):
        d = n * scale(t) * comb(t, k)
        levels = [[base[k, a] + changes[q, b, a] for a in range(j)] for b in range(j)]
        slots = [[cells[q, b, a] for a in range(j)] for b in range(j)]
        changed = [[rows[q, b, a] for a in range(j)] for b in range(j)]
        gaps = [min(high) - max(low) for low, high in zip(levels, levels[1:])]
        require(min(gaps) > 0, 'overlapping bands')
        bands = [[str(min(v)), str(max(v)), max(s), max(r)]
                 for v, s, r in zip(levels, slots, changed)]
        expected = dict(d=str(d), bands=bands, min_gap=min(gaps) / d, lead=gaps[-1] / d,
                        max_cells=max(map(max, slots)), max_rows=max(map(max, changed)))
        require(canonical(expected) == canonical(pack['config'][key][mode]),
                f'{key}/{mode} summary mismatch')
        # An actual permutation cannot use the same judge twice.
        exact = [min(high[a] - low[z] for a in range(j) for z in range(j) if a != z)
                 for low, high in zip(levels, levels[1:])]
        results[f'{key}/{mode}'] = dict(d=str(d), min_gap_num=str(min(exact)),
                                         lead_num=str(exact[-1]), total_cells=maximum_total(slots),
                                         total_model_rows=maximum_total(changed))
    return dict(pack_sha256=digest(pack), n=n, t=t, j=j, rankings_per_certificate=factorial(j),
                verified=len(results), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--directory', type=Path, help='directory with the bands and cuts files')
    source.add_argument('--replay', type=Path, help='standalone .json.gz witness')
    parser.add_argument('--task', choices=('gsm', 'college_math'))
    parser.add_argument('--part', choices=('selection', 'deployment'))
    parser.add_argument('--pack', action='store_true', help='also write anonymous .json.gz')
    parser.add_argument('--out', type=Path, default=os.environ.get('RANK_PRIVATE'))
    args = parser.parse_args()
    if args.replay:
        if args.task or args.part or args.pack:
            parser.error('replay takes no panel options')
        print(json.dumps(verify_pack(parse(gzip.decompress(args.replay.read_bytes())))))
        return
    if not args.task or (args.pack and not args.out):
        parser.error('source verification needs --task, writing packs needs --out or RANK_PRIVATE')
    from rank2.panel import load
    for part in ([args.part] if args.part else ['selection', 'deployment']):
        stem = f'{args.task}_{part}'
        public, cuts = (parse((args.directory / f'{stem}_{kind}.json').read_bytes())
                        for kind in ('bands', 'cuts'))
        pack = compile_witness(load(args.task, part), public, cuts)
        report = verify_pack(pack)
        report.update(source=public['source'], public_sha256=digest(public))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            if args.pack:
                data = gzip.compress(canonical(pack), mtime=0)
                (args.out / f'{stem}_witness.json.gz').write_bytes(data)
            (args.out / f'{stem}_verified.json').write_bytes(canonical(report) + b'\n')
        print(stem, report['verified'], 'certificates verified, pack SHA-256', report['pack_sha256'])


if __name__ == '__main__':
    main()
