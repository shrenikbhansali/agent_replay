"""Exact checks for the binary assignment contrasts. Runs with the Python standard library."""
from fractions import Fraction
from itertools import product


def bits(n):
    return tuple(product((0, 1), repeat=n))


def sign(cell):
    return (-1)**sum(cell)


def assignment(n, k):
    """k is acceptance under A minus acceptance under B, or first minus last probability."""
    assert -1 <= k <= 1
    dist = {x: (1+Fraction(k)*sign(x))/2**n for x in bits(n)}
    assert sum(dist.values()) == 1
    return dist


def project(dist, omit):
    marginal = {}
    for cell, weight in dist.items():
        rest = cell[:omit]+cell[omit+1:]
        marginal[rest] = marginal.get(rest, 0)+weight
    return marginal


def paired(dist, response):
    return sum(prob*response[cell] for cell, prob in dist.items())


def coefficient(dist):
    return sum(q*sign(x) for x, q in dist.items())


def check(n):
    cases = bits(n)
    uniform = assignment(n, 0)
    reverse = assignment(n, -1)
    original = assignment(n, 1)
    # For all possible half-blocks of the binary cube, the only two balanced
    # deterministic allocations are the two complementary parities.
    admissible = []
    for inclusion in product((0, 1), repeat=2**n):
        if sum(inclusion) != 2**(n-1):
            continue
        dist = {x: Fraction(flag, 2**(n-1)) for x, flag in zip(cases, inclusion, strict=True)}
        if all(project(dist, j) == project(uniform, j) for j in range(n)):
            admissible.append(dist)
    assert len(admissible) == 2 and original in admissible and reverse in admissible
    for i in range(-12, 13):
        k = Fraction(i, 12)
        p = assignment(n, k)
        assert coefficient(p) == k
        for j in range(n):
            assert project(p, j) == project(uniform, j)
        if n == 3:
            observed = [2*sum(q for (s, x, y), q in p.items() if s == tag and x == y)
                        for tag in (0, 1)]
            assert observed[0]-observed[1] == k
        else:
            assert sum(q for (x, y), q in p.items() if x == y) == (1+k)/2
        # Point-mass functions span all possible losses, including normalized token losses.
        for x in cases:
            loss = {u: int(u == x) for u in cases}
            chi = sum(sign(z)*loss[z] for z in cases)*Fraction(1, 2**n)
            assert paired(p, loss) == paired(uniform, loss) + k*chi
            assert paired(original, loss)-paired(reverse, loss) == 2*chi
            assert (paired(original, loss)+paired(reverse, loss))/2 == paired(uniform, loss)
    return len(admissible)


def main():
    assert check(3) == check(2) == 2
    # Illustration in the paper. s=0 denotes A, d and y index two verified programs.
    for k in (1, -1):
        data = assignment(3, k)
        print("A keeps" if k > 0 else "B keeps",
              [(("A", "B")[s], d, y) for (s, d, y), q in data.items() if q])
    print("All pairwise projections, signed differences and mixture identities verified.")


if __name__ == "__main__":
    main()
