"""Synthetic differential and corruption tests. No archive or file access."""
from fractions import Fraction
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rank2 import check_solve_trial as c
import rank2
from rank2 import echo, recognition, solve_nq_grade, span_metric

# Only unrelated Hotpot constants enter the cluster utility on import.
# Isolate those constants so the offline tests need neither Arrow nor model code.
with patch.dict(vars(rank2)), patch.dict("sys.modules", {
        "rank2.hotpot_panel": SimpleNamespace(SEED=0),
        "rank2.hotpot_decision": SimpleNamespace(SIGNS={}, STAGES=())}):
    from rank2 import solve_decision as d


def fixture(k=8, seed=11):
    rng = np.random.default_rng(seed)
    n = 29
    def raw(width):
        return rng.choice(["z", "x", "X!", "y", "", "a", "x y y"], (n, width))
    groups = np.array([str(200 * seed + (i // 4)) for i in range(n)])
    answers = raw(k)
    direct = {a: raw(3) for a in "qeb"}
    answers[0] = ""
    for a in "qeb":
        direct[a][0] = "the"
    scores = {a: rng.integers(-2, 3, size=(n, 3, k)).astype(float) for a in "qeb"}
    scores["e"][1] = 0.
    y = rng.integers(2, size=answers.shape).astype(float)
    yd = {a: rng.integers(2, size=(n, 3)).astype(float) for a in "qeb"}
    picks = {}
    for w in (4, k):
        picks[w] = {"learned": rng.integers(w, size=n)}
        for a in "qeb":
            picks[w]["full/" + a] = rng.integers(w, size=(n, 3))
            picks[w]["max/" + a] = scores[a][:, :, :w].argmax(2)
    return dict(answers=answers, direct=direct, scores=scores, groups=groups), picks, y, yd


def strings(panel):
    f = np.frompyfunc(c.normalize, 1, 1)
    return f(panel["answers"]), {a: f(s) for a, s in panel["direct"].items()}


class TestReplay(unittest.TestCase):
    def test_direct_and_exclusion(self):
        for k in (10, 31):
            p, picks, y, yd = fixture(k)
            labels, direct = strings(p)
            first = d.direct_values(p, picks, y, yd, span_metric.normalize)
            second = c.direct_rows(y, yd, labels, direct, p["scores"], picks)
            rec = d.proposal(p, picks, "e", span_metric.normalize)
            old = recognition.values(rec, y, yd["q"], yd["e"])
            new = c.exclude_rows(y, yd, labels, direct, p["scores"])
            self.assertEqual(new["4/eligible"][0], 0)
            self.assertEqual(new["4/nonmatch"][0], 0)
            for a, b in [(first, second), (old, new)]:
                for name, col in b.items():
                    np.testing.assert_allclose(col, a[name], atol=1e-14, err_msg=name)
                target = d.historical_intervals(a, p["groups"], 765, draws=191)
                c.intervals(c.Checks(), "synth", b, p["groups"], target, 765, draws=191)
                target[next(iter(b))]["mean"] += .01
                with self.assertRaises(ValueError):
                    c.intervals(c.Checks(), "synth", b, p["groups"], target, 765, draws=191)
            picks[4]["max/e"][1, 0] = 3
            with self.assertRaises(ValueError):
                c.direct_rows(y, yd, labels, direct, p["scores"], picks)

    def test_echo(self):
        for k in (10, 31):
            train, _, y0, yd0 = fixture(k, 17)
            p, _, y, yd = fixture(k)
            rates = d.reliability(train["groups"], y0)
            labels, direct = strings(p)
            fallback = c.plurality(labels, rates)
            for a in "qe":
                def panel(data):
                    return echo.Panel(data["scores"][a], data["direct"][a], data["answers"],
                                      d.vote(data["answers"], span_metric.normalize, rates),
                                      data["groups"])
                policy = echo.fit(panel(train), panel(p), yd0[a], y0, normalize=span_metric.normalize,
                                  weighting="group", tags=c.TAGS)
                table = echo.analyze(policy, yd[a], y, draws=135, seed=c.SEEDS[2])
                mat = c.echo_stats(p["groups"], y, yd[a], labels, direct[a], p["scores"][a], fallback)
                c.check_echo(c.Checks(), table, mat, a, draws=135)
                table["metrics"]["quota/gain"]["lower"] -= .01
                with self.assertRaises(ValueError):
                    c.check_echo(c.Checks(), table, mat, a, draws=135)

    def test_grades(self):
        refs = [["the", "a,b c"], ["z y", "xx"], ["foo y y", "x-y", "the year"]]
        answers = np.array([["", "THE", "A", "a,b c"], ["y z z", "z!", "xx", ""],
                            ["foo y", "y y", "  the year", "xy"]], object)
        nq = c.grade("nq", answers, refs)
        span = c.grade("span", answers, refs)
        for k, y in solve_nq_grade.grade_strings(answers, refs).items():
            self.assertEqual(y.tobytes(), nq[k].tobytes())
        target = np.array([[span_metric.score(s, r) for s in line] for line, r in zip(answers, refs)])
        for i, k in enumerate(("em", "f1")):
            self.assertEqual(target[:, :, i].tobytes(), span[k].tobytes())
        self.assertEqual(0., nq["quasi_exact_match"][0, 0])
        self.assertEqual(1., span["em"][0, 0])
        self.assertNotEqual(nq["f1_score"][1, 0], span["f1"][1, 0])

    def test_seal_gate(self):
        common = dict(job="123", pins={"a": "b"}, metric="em")
        lock = dict(common, task="span", echo={a: {"actions": a} for a in "qe"})
        linked = dict(common, computed={"em": {}}, draws=c.DRAWS,
                      seal=c.digest(json.dumps(lock).encode()))
        tables = {a: dict(actions=a, bootstrap="exponential", quota=.25,
                          draws=c.DRAWS, seed=c.SEEDS[2]) for a in "qe"}
        def file(obj):
            p = Mock()
            p.is_file.return_value = True
            p.is_symlink.return_value = False
            p.read_bytes.side_effect = lambda: json.dumps(obj).encode()
            return p
        files = {"echo": file(dict(linked, panels=tables, seed=c.SEEDS[2])),
                 "assess": file(dict(linked, seeds=c.SEEDS[:2]))}
        trial = SimpleNamespace(seal=lambda _: file(lock), result=lambda _, mode: files[mode],
                                pins=lambda _: common["pins"], prepare=Mock())
        c.gate("span", trial)
        tables["e"]["actions"] = "changed"
        with self.assertRaises(ValueError):
            c.replay("span", trial)
        trial.prepare.assert_not_called()
        tables["e"]["actions"] = "e"
        lock["job"] = "42"
        with self.assertRaises(ValueError):
            c.gate("span", trial)

    def test_paired_synthetic_replay(self):
        train, _, y0, yd0 = fixture(10, 72)
        p, choices, _, _ = fixture(10)
        p["mask"] = np.arange(len(p["groups"])) % 5 != 1
        y = p["grades"] = c.grade("span", p["answers"], [["x"]] * len(p["mask"]))
        dy = {a: c.grade("span", s, [["x"]] * len(p["mask"])) for a, s in p["direct"].items()}
        use = p["mask"]
        sub = {k: ({a: s[use] for a, s in x.items()} if isinstance(x, dict) else x[use])
               for k, x in p.items()}
        picks = {w: {k: x[use] for k, x in z.items()} for w, z in choices.items()}
        groups = sub["groups"]
        grades = y["em"][use]
        direct = {a: z["em"][use] for a, z in dy.items()}
        raw = d.direct_values(sub, picks, grades, direct, span_metric.normalize)
        exc = recognition.values(d.proposal(sub, picks, "e", span_metric.normalize),
                                 grades, direct["q"], direct["e"])
        labels = ("/nonmatch:", "/nonmatch_both_wrong:", "/eligible:", "/e-upper:", "/e-solve_e:")
        exc = {k: v for k, v in exc.items() if ":" not in k or any(s in k for s in labels)}
        target = dict(direct=d.historical_intervals(raw, groups, c.SEEDS[0]),
                      exclusion=d.historical_intervals(exc, groups, c.SEEDS[1]),
                      conditional={str(w): recognition.conditional(exc, w, d.weights(groups))
                                   for w in (4, 10)})
        public = dict(n=len(groups), groups=len(set(groups)), metrics={"em": target})
        hashes = {k: {a: c.digest(z[k].tobytes()) for a, z in dy.items()} for k in y}
        assess = dict(panels={"primary": public}, computed=hashes)
        rates = d.reliability(train["groups"], y0)
        e = {"panels": {}}
        policies = {}
        for a in "qe":
            def make(data):
                return echo.Panel(data["scores"][a], data["direct"][a], data["answers"],
                                  d.vote(data["answers"], span_metric.normalize, rates), data["groups"])
            acts = echo.fit(make(train), make(sub), yd0[a], y0, normalize=span_metric.normalize,
                            tags=c.TAGS, weighting="group")
            policies[a] = acts
            e["panels"][a] = echo.analyze(acts, direct[a], grades, draws=11, seed=c.SEEDS[2])
        receipt = dict(order=list(range(10)), rates=list(map(str, rates)))
        gate = (["a", "b", "c"], dict(receipt, job="333"), assess, e)
        trial = SimpleNamespace(prepare=lambda _: (receipt, (p, choices, None, policies)))
        original = c.check_echo
        with patch.object(c, "gate", return_value=gate), patch.object(
                c, "project", return_value=[["x"]] * len(p["mask"])), patch.object(
                c, "check_echo", side_effect=lambda *args: original(*args, draws=11)):
            self.assertTrue(c.replay("span", trial)["pass"])
            hashes["em"]["e"] = "broken"
            with self.assertRaises(ValueError):
                c.replay("span", trial)

    def test_boundary(self):
        m = np.array([0., 1., .25, .125])
        good = np.array([0., .5, .2, .125])
        z = c.quota(m, good, np.full(4, .5))
        np.testing.assert_allclose(z, [.125, .125, .2, .125 + .125 * .375 / .875])
        labels = [["", "x", "x", "y"]]
        self.assertEqual(c.plurality(labels, [Fraction(x, 6) for x in [3, 1, 2, 1]])[0], 0)


if __name__ == "__main__":
    unittest.main()
