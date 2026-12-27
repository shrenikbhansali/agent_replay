import unittest
import numpy as np
from v4.reliability import Slate, crossfit, fit, sigmoid, logit, outcomes, select, odds


def simulated(seed=140601, n=120, names=("a", "b", "c", "d")):
    rng = np.random.default_rng(seed)
    f = rng.binomial(1, 0.75, (n, 4))
    p = rng.random((4, n, 4))
    p /= p.sum(-1, keepdims=True)
    y = (p.mean(0) > [0.32, 0.31, 0.26, 0.20]).astype(int) * f
    return Slate(names, p, f, y, rng.integers(0, 4, n))


class TestReliability(unittest.TestCase):
    def test_moments(self):
        panel = simulated()
        for level in ("one", "all"):
            params = fit(panel, panel, level)
            logits = logit(panel.scores)
            if level == "one":
                logits = logits[panel.rotation, np.arange(len(panel.rotation))][None]
            p = sigmoid(logits + params["bias"])
            achieved = (p * panel.feasible).sum((0, 1)) / (p.shape[0] * panel.feasible.sum(0))
            self.assertTrue(np.allclose(achieved, sigmoid(odds(panel)), atol=1e-7))
            result = outcomes(panel, params)
            self.assertTrue(np.array_equal(result["average_shift"], result["average_raw"]))
            self.assertTrue(np.isfinite(params["coef"]).all())

    def test_held_out_labels(self):
        panel = simulated()
        groups = np.arange(len(panel.rotation)) % 6
        yp = panel.passed.copy()
        yp[groups == 0] = 0
        altered = Slate(panel.names, panel.scores, panel.feasible, yp, panel.rotation)
        scores, params = crossfit(panel, panel, groups)
        second, parameters = crossfit(altered, altered, groups)
        self.assertEqual(params[0], parameters[0])
        self.assertEqual(second["average_center"][groups == 0].sum(), 0)
        self.assertGreater(scores["average_center"][groups == 0].sum(), 0)

    def test_sparse_and_tied(self):
        n = 10
        p = Slate(
            ("c", "b", "a", "d"),
            np.full((4, n, 4), 0.25),
            np.zeros((n, 4), int),
            np.zeros((n, 4), int),
            np.zeros(n, int),
        )
        params = fit(p, p)
        choices = select(p.names, p.scores, p.feasible, params)
        self.assertTrue(all((x == 2).all() for x in choices.values()))
        valid = p.feasible.copy()
        valid[0, 1] = 1
        choices = select(p.names, p.scores, valid, params)
        self.assertTrue((choices["raw"][:, 0] == 1).all())

    def test_verification_rotation(self):
        p = simulated()
        q = Slate(
            p.names, np.broadcast_to(p.scores[:1], p.scores.shape), p.feasible, p.passed, p.rotation
        )
        k = outcomes(q, fit(q, q))
        for rule in ["raw", "add", "shift", "center", "logistic"]:
            self.assertTrue(np.array_equal(k["average_" + rule], k["pooled_" + rule]))
            self.assertFalse(k["range_" + rule].any())


class TestComparators(unittest.TestCase):
    def test_source_only_vote(self):
        from types import SimpleNamespace
        from v4.report_reliability import votes

        names = ["A", "B", "C", "D"]
        signals = {"A": [1, 1], "B": [2, 2], "C": [2, 3], "D": [3, 4]}
        p = SimpleNamespace(
            rows=[{}, {}], cluster=np.array([1, 2]), ok={x: np.full(2, int(x == "A")) for x in names}
        )
        source = SimpleNamespace(
            ok={"A": np.ones(10), "B": np.zeros(10), "C": np.zeros(10), "D": np.zeros(10)}
        )
        res = votes(p, names, signals, source)
        self.assertEqual(res["vote"].tolist(), [0, 1])
        self.assertEqual(res["weighted"].tolist(), [1, 1])

    def test_predecessor_order(self):
        from v4.report_reliability import fixed_priority

        p = simulated()
        new = simulated(140602, n=20, names=("e", "b", "c", "d"))
        rank = np.argsort(-p.passed.mean(0), kind="stable")
        expected = [next((y[i] for i in rank if f[i]), 0) for y, f in zip(new.passed, new.feasible)]
        self.assertEqual(fixed_priority(new, p).tolist(), expected)

    def test_protocol_hash(self):
        from tiebench import sha256_file
        from v4.four_transfer import PRE, ROOT

        self.assertEqual(sha256_file(ROOT / "prereg/v4_four_transfer.md"), PRE)
