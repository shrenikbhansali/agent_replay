"""Small synthetic checks, including exhaustive equal-exposure display laws."""
from fractions import Fraction
from io import BytesIO
from itertools import permutations, product
import json
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from rank2 import verify_joint as v


def example():
    # All four movable endpoints are passes. Use a fifth, frozen row to
    # impose a fractional best-of-four total on only one model.
    y = [True, True, False, False]
    rows = [[10, 6, 5, 3], [0, 4, 5, 5], [14, 2, 8, 1], [-3, 9, 8, 6]]
    panel = [(y, [[1, 2]], [row[:], row[:], row[:]]) for row in rows]
    panel.append((y, [[1, 2]], [[8, 0, 8, 0], [1, 0, 6, 0], [1, 0, 6, 0]]))
    return panel, [{1, 2, 3} for _ in rows] + [{0, 1, 2, 3}]


def brute(panel, locked):
    candidates = {1: [], -1: []}
    for i, r in permutations(range(len(panel)), 2):
        a, _, (x,) = panel[i]
        b, _, (z,) = panel[r]
        for j, s in product(range(len(x)), range(len(z))):
            if j in locked[i] or s in locked[r] or sum(a) != sum(b) or a[j] != b[s]:
                continue
            u, w = x[:], z[:]
            u[j], w[s] = z[s], x[j]
            if (not all(x[j] > x[k] and u[j] < u[k] for k in range(len(x)) if k != j)
                    or not all(z[s] < z[k] and w[s] > w[k] for k in range(len(z)) if k != s)):
                continue

            def grade(labels, scores):
                idx = [h for h in range(len(labels)) if scores[h] == max(scores)]
                return Fraction(sum(labels[h] for h in idx), len(idx))
            change = grade(a, u) + grade(b, w) - grade(a, x) - grade(b, z)
            if abs(change) == 1:
                candidates[change].append((abs(x[j] - z[s]), i, j, r, s))
    out = {}
    for d, choices in candidates.items():
        used = set()
        out[d] = []
        for _, i, j, r, s in sorted(choices):
            if not used & {i, r}:
                out[d].append((i, j, r, s))
                used.update([i, r])
    return out


class TestSwaps(unittest.TestCase):
    def test_permutation_certificate(self):
        panel, frozen = example()
        info = v.prove(panel, frozen, (2, 3, 4), Fraction(1, 2), max_pairs=1)
        self.assertTrue(info["passed"])
        self.assertEqual(info["strict_orders"], 6)
        self.assertEqual(info["min_adjacent"], "1/2")
        self.assertEqual(info["max_entries"], 2)
        for order in permutations(range(3)):
            values = []
            for rank, j in enumerate(order):
                sign = -1 if not rank else 1
                choice = v.pack(panel, frozen, j)[sign][:abs(rank-1)]
                values.append(v.replay(panel, frozen, j, choice, sign))
            self.assertTrue(values[0] < values[1] < values[2])
        with self.assertRaises(ValueError):
            v.prove(panel, frozen, (2, 3, 4), 1)
        self.assertFalse(v.prove(panel, frozen, (2, 3, 4), 0, max_pairs=0)["passed"])
        self.assertFalse(v.prove(panel, frozen, (2, 3, 4), 0, generators=range(len(panel)))["passed"])
        self.assertTrue(v.prove(panel, frozen, (2, 3, 4), 0, generators="aabbc")["passed"])

    def test_opposite_grade_and_orientation(self):
        panel, frozen = example()
        for negate in (True, False):
            p = [([not y if negate else y for y in labels], pairs, scores)
                 for labels, pairs, scores in panel]
            for sign, moves in v.pack(p, frozen, 0).items():
                self.assertTrue(moves)
                i, j, r, s = moves[0]
                original = [p[g][2][0] for g in (i, r)]
                updated = [x[:] for x in original]
                updated[0][j], updated[1][s] = updated[1][s], updated[0][j]
                # All perfect matchings, independently chosen in the two rows.
                # Each edge can display its correct endpoint on either side.
                for m, n in product(permutations([2, 3]), repeat=2):
                    for sides in product([0, 1], repeat=4):
                        def total(scores):
                            hit = 0
                            for t, (row, order) in enumerate(zip(scores, (m, n))):
                                for first, second in enumerate(order):
                                    l, u = (first, second) if sides[t*2 + first] else (second, first)
                                    hit += p[i][0][l if row[l] > row[u] else u]
                            return hit
                        self.assertEqual(total(original), total(updated))
                self.assertEqual(v.replay(p, frozen, 0, moves, sign),
                                 sum(v.best(y, cols[0]) for y, _, cols in p) + sign*len(moves))

    def test_disjoint_and_frozen(self):
        p, frozen = example()
        pair = (0, 0, 1, 0)
        for choices in ([pair, pair], [(1, 0, 0, 0)], [(0, 1, 1, 0)], [(0, 0, 0, 1)]):
            with self.assertRaises(ValueError):
                v.replay(p, frozen, 0, choices, 1)
        with self.assertRaises(ValueError):
            v.replay(p, frozen, 0, [pair], 1, generators="abcde")
        with self.assertRaises(ValueError):
            v.replay(p, frozen, 0, [pair], -1)
        p[0][2][0][1] = 10
        with self.assertRaises(ValueError):
            v.replay(p, frozen, 0, [pair], 1)
        self.assertFalse(v.pack(p, frozen, 0)[1])

    def test_random_small(self):
        rng = Random(135)
        total = 0
        for _ in range(70):
            panel, locked = [], []
            for i in range(9):
                labels = [True, False, rng.choice([True, False]), rng.choice([True, False])]
                row = [rng.randrange(-7, 8) for _ in labels]
                panel.append((labels, [], [row]))
                locked.append({j for j in range(4) if rng.random() < .15})
            moves = v.pack(panel, locked, 0)
            self.assertEqual(moves, brute(panel, locked))
            total += sum(map(len, moves.values()))
            for k in moves:
                v.replay(panel, locked, 0, moves[k], k)
        self.assertGreater(total, 0)

    def test_errors_and_text_providers(self):
        panel, _ = example()
        names = ["a.json", "b.json", "c.json", "NaiveVerbosityModel.json"]
        files = {}
        for k, name in enumerate(names):
            rows = []
            for i, (labels, pairs, scores) in enumerate(panel):
                row = dict(question_id=i, model_name="generator", scores=labels,
                           sampled_conflict_pairs=pairs, prompt="hello  world" if i else "hello world")
                if k != 1:
                    for j in range(4):
                        row[f"response_{j+1}"] = "x  y" if i < 2 and j == 0 else f"z{i}-{j}"
                row.update({f"score_{j+1}": x for j, x in enumerate(scores[k % 3])})
                if (k == 0 and i == 3) or (k == 2 and i == 4) or (k == 3 and i == 2):
                    row["score_1"] = row["score_3"] = "$ERROR$"
                rows.append(row)
            files[name] = rows[::-1]

        class Memory:
            def __truediv__(self, name):
                if name == "board.json":
                    board = {"gpqa_best_of_k": dict.fromkeys(names)}
                    return SimpleNamespace(read_bytes=lambda: json.dumps(board).encode())
                b = BytesIO()
                with ZipFile(b, "w") as f:
                    for file, data in files.items():
                        f.writestr(file, json.dumps(data))
                return b

        with patch.multiple(v, ROWS=len(panel), MODELS=3, WIDTH=4):
            locked, groups, info = v.archive_locks(Memory(), panel)
            self.assertEqual(groups, ("generator",) * 5)
            self.assertEqual(info["repeated_slots"], 2)
            self.assertEqual(info["error_rows"], 2)
            self.assertEqual(info["text_providers"], 3)
            self.assertEqual(locked, [{0, 1, 2}, {0, 1, 2}, {1, 2}, set(range(4)), set(range(4))])
            files["c.json"][0]["response_4"] = "changed"
            with self.assertRaises(ValueError):
                v.archive_locks(Memory(), panel)


if __name__ == "__main__":
    unittest.main()
