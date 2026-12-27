import itertools
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import audit


def row(x, y, flip=False, fit="A"):
    return dict(
        first="Y" if flip else "X",
        second="X" if flip else "Y",
        fit=fit,
        grade_first="4" if flip else "5",
        grade_second="5" if flip else "4",
        original=x,
        reversed=y,
    )


def brute(pairs):
    # Independent check from actual decisions. Offsets are integral scores or midpoints.
    states = {}
    for i in range(-11, 12):
        states[i] = set(j for j, (x, y) in enumerate(pairs) if (2 * x - i) * (2 * y + i) < 0)
    return dict(
        n=len(pairs),
        before=len(states[0]),
        minimum=min(map(len, states.values())),
        protected=min(len(s) for s in states.values() if s <= states[0]),
    )


class Checks(unittest.TestCase):
    def test_example(self):
        ex = json.loads(audit.DEFAULT.read_text())
        t = ex["train"]
        self.assertEqual(t["earlier"], 7185)
        self.assertEqual(t["later"], 0)
        for k in ("wins", "losses"):
            self.assertEqual(sum(r[k] for r in t["sources"].values()), 7185)
        d = audit.evaluate(ex["test"])
        self.assertEqual([d[k]["n"] for k in ("earlier", "later", "pooled")], [2643, 2418, 5061])
        self.assertEqual(
            [round(d[k]["change"], 2) for k in ("earlier", "later", "pooled")], [4.12, -4.76, -0.12]
        )
        self.assertEqual(d["offsets"], dict(n=5061, before=546, minimum=274, protected=286))

    def test_header_and_missing(self):
        with TemporaryDirectory() as f:
            path = Path(f) / "e.csv"
            for bad in [
                "",
                ",".join(audit.TRAIN),
                ",".join(audit.TRAIN) + "\nX,Y,,1,first",
                ",".join(audit.TRAIN) + "\n X,Y,2,2,first",
            ]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    list(audit.rows(path, audit.TRAIN))

    def test_training(self):
        r = row(2, 4)
        r["chosen"] = "second"
        q = dict(r, grade_first="4.000")
        t = audit.training([r, q, q, dict(q, chosen="first")])
        self.assertEqual((t["earlier"], t["later"], t["strict"], t["lower_chosen"]), (1, 2, 1, 1))
        self.assertAlmostEqual(t["sources"]["Y"]["balance"], 1 / 3)

    def test_reject(self):
        r = row(1, 1)
        for k, v in [
            ("first", "Y"),
            ("original", "NaN"),
            ("reversed", "-Infinity"),
            ("grade_first", "4"),
            ("grade_second", "missing"),
        ]:
            with self.assertRaises(ValueError):
                audit.compress([{**r, k: v}])

    def test_sign(self):
        # A zero margin gets half credit in accuracy. It can agree with either sign in the bound.
        d = audit.evaluate(audit.compress([row(0, 3), row(1, -3), row(-2, -2)]))
        self.assertEqual(d["offsets"]["before"], 1)
        self.assertEqual(d["pooled"]["original"], 50)
        self.assertIsNone(d["later"])

    def test_reverse_display(self):
        a = [row(1, -1), row(-2, 2), row(2, -3)]
        b = [row(-1, 1, True), row(-2, 2), row(-2, 3, True)]
        z = audit.evaluate(audit.compress(a))
        t = audit.evaluate(audit.compress(b))
        self.assertEqual(z["pooled"], t["pooled"])
        self.assertEqual(z["offsets"], t["offsets"])
        self.assertNotEqual(z["earlier"], t["earlier"])

    def test_separate(self):
        x = row(1, -1)
        y = row(-1, 1)
        for label, lost in [({}, 1), (dict(fit="B"), 0), (dict(second="Z"), 0)]:
            a = audit.evaluate(audit.compress([x, {**y, **label}]))
            self.assertEqual(a["offsets"]["minimum"], lost)

    def test_precision(self):
        a = "1.00000000000000000000000000000001"
        self.assertEqual(
            audit.evaluate(audit.compress([row(1, -1), row(a, "-" + a)]))["offsets"]["minimum"], 1
        )

    def test_grid(self):
        for xs in itertools.product(itertools.product(range(-1, 2), repeat=2), repeat=3):
            d = audit.evaluate(audit.compress([row(x, y) for x, y in xs]))
            self.assertEqual(d["offsets"], brute(xs))

    def test_random(self):
        rng = random.Random(20261227)
        for _ in range(150):
            xs = [(rng.randrange(-5, 6), rng.randrange(-5, 6)) for _ in range(rng.randrange(1, 41))]
            d = audit.evaluate(audit.compress([row(x, y) for x, y in xs]))
            self.assertEqual(d["offsets"], brute(xs))


if __name__ == "__main__":
    unittest.main()
