"""Small exhaustive and tamper tests. No panel files, numerical packages or solver."""
from fractions import Fraction
import gzip
import hashlib
from itertools import combinations, permutations, product
import json
from math import comb
import unittest

from rank2.verify_bands import (canonical, compile_witness, mass, maximum_total, parse,
                                rotate, verify_pack)


class Row(list):
    def tolist(self):
        return list(self)


class Table(list):
    def __init__(self, data, shape):
        super().__init__(map(Row, data))
        self.shape = shape


class FakePanel:
    def __init__(self, n):
        self.models = ('blue', 'orange')
        self.strata = ['private'] * n
        self.s = Table([[[v, v] for v in (4, 3, 2, 1)] for _ in range(n)], (n, 4, 2))
        self.y = Table([[1, 0, 0, 1] for _ in range(n)], (n, 4))
        self.same = Table([list(range(4)) for _ in range(n)], (n, 4))

    def fingerprint(self):
        return 'a' * 64

    def cached(self):
        return self


def bind(public, cuts):
    for key, modes in cuts.items():
        for mode, proof in modes.items():
            raw = json.dumps(proof, separators=(',', ':')).encode()
            public['config'][key][mode]['sha256'] = hashlib.sha256(raw).hexdigest()


def fixture(cancelling=False):
    panel = FakePanel(2)
    config = {'4_1': {}, '4_2': {}}
    public = {'source': panel.fingerprint(), 'config': config}
    cuts = {'4_1': {}, '4_2': {}}
    low, gap, cost = ('12', .5, 2) if cancelling else ('0', 1., 4)
    for mode in ('order', 'leader'):
        config['4_2'][mode] = {
            'min_gap': gap, 'lead': gap, 'd': '24', 'max_cells': cost, 'max_rows': 2,
            'bands': [[low, low, cost, 2], ['24', '24', 0, 0]],
        }
        changes = [[[0, 1], [1, 3]] if cancelling else [[0, 2], [1, 2]] for _ in range(2)]
        cuts['4_2'][mode] = [changes, [[], []]]
    bind(public, cuts)
    return panel, public, cuts


def check(panel, public, cuts):
    return verify_pack(compile_witness(panel, public, cuts, primary=4))


class Arithmetic(unittest.TestCase):
    def test_every_four_slot_order_and_grade(self):
        for y in product(range(2), repeat=4):
            for s in product(range(3), repeat=4):
                levels = sorted(set(s), reverse=True)
                word = tuple((sum(y[i] for i in range(4) if s[i] == v),
                              sum(1 - y[i] for i in range(4) if s[i] == v)) for v in levels)
                for k in range(1, 5):
                    brute = Fraction()
                    for subset in combinations(range(4), k):
                        top = max(s[i] for i in subset)
                        hits = [y[i] for i in subset if s[i] == top]
                        brute += Fraction(sum(hits), len(hits))
                    self.assertEqual(Fraction(mass(4, k, word), 12 * comb(4, k)),
                                     brute / comb(4, k))
                if sum(y) in (0, 4):
                    continue
                for u in range(1, len(levels)):
                    moved = {i for i in range(4) if s[i] in levels[:u]}
                    other, shift = rotate(word, len(moved))
                    self.assertEqual(other, word[u:] + word[:u])
                    s2 = [v - 4 if i in moved else v for i, v in enumerate(s)]
                    def grid(score):
                        return sum(1 + (score[i] > score[h]) - (score[i] < score[h])
                                   for i in range(4) if y[i] for h in range(4) if not y[h])
                    self.assertEqual(shift, grid(s2) - grid(s))

    def test_assignment_cost(self):
        costs = [[0, 7, 9], [4, 7, 12], [1, 3, 2]]
        self.assertEqual(maximum_total(costs),
                         max(sum(costs[i][a] for i, a in enumerate(p))
                             for p in permutations(range(3))))

    def test_exact_gap_excludes_repeated_judge(self):
        panel, public, cuts = fixture()
        panel = FakePanel(4)
        for mode in ('order', 'leader'):
            public['config']['4_2'][mode] = dict(
                d='48', max_rows=4, max_cells=8, min_gap=.25, lead=.25,
                bands=[['0', '24', 8, 4], ['36', '48', 2, 1]])
            cuts['4_2'][mode] = [[[[r, 2] for r in range(m)] for m in (2, 4)], [[[0, 2]], []]]
        bind(public, cuts)
        report = check(panel, public, cuts)['results']['4_2/order']
        self.assertEqual(report, dict(d='48', min_gap_num='24', lead_num='24',
                                      total_cells=10, total_model_rows=5))

    def test_roundtrip(self):
        for cancellation in (True, False):
            panel, public, cuts = fixture(cancellation)
            pack = compile_witness(panel, public, cuts, 4)
            wire = canonical(pack)
            for secret in (b'blue', b'orange', b'private', b'sha256'):
                self.assertNotIn(secret, wire)
            report = verify_pack(parse(gzip.decompress(gzip.compress(wire))))
            self.assertEqual(report['verified'], 2)
            self.assertEqual(report['rankings_per_certificate'], 2)
            self.assertEqual(report['pack_sha256'], hashlib.sha256(wire).hexdigest())


class Reject(unittest.TestCase):
    def test_identity_and_digest(self):
        panel, public, cuts = fixture()
        public['source'] = 'x'
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            check(panel, public, cuts)
        public['source'] = panel.fingerprint()
        cuts['4_2']['order'][0][0].pop()
        with self.assertRaisesRegex(ValueError, 'cuts digest'):
            check(panel, public, cuts)

    def test_invalid_or_repeated_index_even_with_new_hash(self):
        for pair in ([True, 2], [2, 2], [0, 2], [1, 0], [1, 4], [1, 1.0]):
            panel, public, cuts = fixture()
            cuts['4_2']['order'][0][0][1] = pair
            bind(public, cuts)
            with self.assertRaises(ValueError):
                check(panel, public, cuts)

    def test_tie_cache_and_pure(self):
        panel, public, cuts = fixture()
        panel.s[0][2][0] = panel.s[0][1][0]
        with self.assertRaisesRegex(ValueError, 'splits tie'):
            check(panel, public, cuts)
        panel, public, cuts = fixture()
        panel.same[0][2] = 1
        with self.assertRaisesRegex(ValueError, 'cache'):
            check(panel, public, cuts)
        panel, public, cuts = fixture()
        panel.y[0][:] = [1] * 4
        with self.assertRaisesRegex(ValueError, 'homogeneous'):
            check(panel, public, cuts)

    def test_nonzero_shift_even_when_grade_unchanged(self):
        panel, public, cuts = fixture()
        cuts['4_2']['order'][0][0][0][1] = 1
        bind(public, cuts)
        with self.assertRaisesRegex(ValueError, 'stratum shift'):
            check(panel, public, cuts)

    def test_cross_stratum_cancellation(self):
        panel, public, cuts = fixture(True)
        panel.strata[1] = 'separate'
        with self.assertRaisesRegex(ValueError, 'stratum shift'):
            check(panel, public, cuts)

    def test_cap_and_band_order(self):
        panel, public, cuts = fixture()
        for obj in (cuts, public['config']):
            obj['4_1'], obj['4_2'] = obj['4_2'], {}
        with self.assertRaisesRegex(ValueError, 'cap exceeded'):
            check(panel, public, cuts)
        panel, public, cuts = fixture()
        cuts['4_2']['order'][1][0] = [[0, 2], [1, 2]]
        bind(public, cuts)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            check(panel, public, cuts)

    def test_public_summary(self):
        for key, value in [('d', 24), ('max_cells', 5), ('min_gap', .999), ('lead', True)]:
            panel, public, cuts = fixture()
            public['config']['4_2']['order'][key] = value
            with self.assertRaisesRegex(ValueError, 'summary mismatch'):
                check(panel, public, cuts)
        panel, public, cuts = fixture()
        del public['config']['4_1']
        with self.assertRaisesRegex(ValueError, 'grid'):
            check(panel, public, cuts)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            parse('{"v":1,"v":2}')

    def test_pack_capacity_and_structure(self):
        for issue, reason in [('count', 'group sizes'), ('grades', 'pass counts'),
                              ('used', 'row reused')]:
            pack = compile_witness(*fixture(), primary=4)
            blocks, copies, moves = record = pack['groups'][0][0][0]
            if issue == 'count':
                record[1] += 1
            elif issue == 'grades':
                blocks[0] = [0, 1]
                moves.clear()
            else:
                moves[0][-1] = copies + 1
            with self.assertRaisesRegex(ValueError, reason):
                verify_pack(pack)


if __name__ == '__main__':
    unittest.main()
