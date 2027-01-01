"""Exact verification of the synthetic example. No solver or external data."""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb


def panel(m, a, successes):
    """Fixed slots. The first m slots pass. Higher integer scores win."""
    n = len(successes)
    assert n and any(successes) and 0 < a < m
    # C_i has a passes then a failures. D_i has m-a failures then m-a passes.
    # The unpermuted global score order is C_0 D_0 ... C_(n-1) D_(n-1).
    s = sum(successes)
    start = n - s + 1
    order = list(range(1, start)) + [0] + list(range(start, n))
    by_grade = {False: [], True: []}
    for i, j in enumerate(order):
        c = [2*m*(n-j)-r for r in range(2*a)]
        d = [2*m*(n-i)-2*a-r for r in range(2*(m-a))]
        passes = c[:a]+d[m-a:]
        failures = c[a:]+d[:m-a]
        by_grade[max(passes)>max(failures)].append(tuple(passes+failures))
    return [by_grade[success].pop() for success in successes]


def records(rows, m, a):
    """Every assignment is a permutation. Constant row or column credits suffice."""
    out = []
    for row in rows:
        assert len(set(row)) == 2*m
        matrix = [[int(p > f) for f in row[m:]] for p in row[:m]]
        assert all(len(set(x)) == 1 for x in matrix) or len(set(map(tuple, matrix))) == 1
        assert sum(matrix[i][i] for i in range(m)) == a
        if m <= 4:
            assert all(sum(matrix[i][j] for i, j in enumerate(p)) == a
                       for p in permutations(range(m)))
        out.append(max(row[:m]) > max(row[m:]))
    scores = tuple(tuple(sorted(x for row in rows for x in row[j:j+m])) for j in (0, m))
    return scores, tuple(out)


def F(rows, k):
    """Direct subset counts by position of their largest scalar score."""
    t = len(rows[0])
    return Q(sum(comb(sum(v < x for v in row), k-1)
                 for row in rows for x in row[:t//2]), len(rows)*comb(t, k))


def verify():
    # Enumerate all nonempty solved sets on small panels.
    for m in range(2, 5):
        for a in range(1, m):
            for n in range(1, 6):
                reference = records(panel(m, a, (True,)*n), m, a)[0]
                for bits in product((False, True), repeat=n):
                    if any(bits):
                        assert records(panel(m, a, bits), m, a) == (reference, bits)
    # Check the two possible words when every matching has the same subtotal.
    for m in range(2, 6):
        for a in range(1, m):
            found = set()
            for passes in combinations(range(2*m), m):
                q = [tuple(int(i < j) for j in range(2*m) if j not in passes) for i in passes]
                if sum(q[i][i] for i in range(m)) != a:
                    continue
                if all(sum(q[i][j] for i, j in enumerate(p)) == a
                       for p in permutations(range(m))):
                    found.add(''.join(str(int(i in passes)) for i in range(2*m)))
            assert found == {'1'*a+'0'*m+'1'*(m-a), '0'*(m-a)+'1'*m+'0'*a}
    # All 16! matchings at width 32 are covered by the matrix identity above.
    wins, one = (True,)*16, (True,)+(False,)*15
    gaps = {}
    for a in (15, 14):
        for bits in (wins, one):
            z = panel(16, a, bits)
            assert records(z, 16, a) == (records(panel(16, a, wins), 16, a)[0], bits)
            gaps[a, bits] = [F(z, k) for k in range(1, 33)]
    left = [u-v for u, v in zip(gaps[15,wins], gaps[14,one])]
    right = [u-v for u, v in zip(gaps[15,one], gaps[14,wins])]
    assert left[0] == right[0] == 0 and left[1] == right[1] == Q(1,31)
    assert all(x > 0 > y for x, y in zip(left[2:], right[2:]))
    assert left[-1] == -right[-1] == Q(15,16)
    return left, right


if __name__ == '__main__':
    left, right = verify()
    print('K, A-minus-B percentage points in the two synthetic panels')
    for k in (2, 3, 8, 16, 32):
        print(k, *(f'{float(row[k-1]*100):+.2f}' for row in (left,right)))
    print('PASS')
