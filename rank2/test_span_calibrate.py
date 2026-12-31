"""Synthetic tests for the SQuAD calibration port. No archive imports or jobs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rank2 import span_calibrate as c
from rank2 import veto_nq as v

TAGS = ("one", "two", "three")


def synthetic(seed, sizes, prior=False):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"{seed}_{i}" for i in range(len(sizes))], sizes)
    n = len(groups)
    words = np.array(["", "bear", "a Bear", "Lake!", "rock", "wood", "the", "red rock"])
    labels = rng.integers(len(words), size=(n, 10))
    answers = words[labels].tolist()
    tokens = np.where(labels == 2, 1, labels)
    y = (tokens == rng.choice([1, 3, 4, 5, 7], size=(n, 1))).astype(float)
    context = ["red rock bear wood Lake" if i % 3 else "bear red rock" for i in range(n)]
    scores = {a+"/"+t: rng.normal(size=(n, 10)) + h*y for a, h in zip(c.ARMS, (.2, 1., .3))
              for t in TAGS}
    data = c.bank(groups, answers, context, scores)
    if prior:
        original = v.bank(groups, answers, context, scores)
        for attr in ("labels", "support", "lexical"):
            np.testing.assert_equal(getattr(data, attr), getattr(original, attr))
    return data, y


def comparators(acts):
    # Same raw choices, arbitrary grade-free window controls for the interval test.
    out = {}
    for k, a in acts.items():
        d = {arm: np.column_stack([a["max/"+arm+"/"+t] for t in TAGS]) for arm in c.ARMS}
        for key in ("sw", "swd", "local", "local_vote", "consensus", "selected", "f1vote",
                    "anchor", "surface", "plurality"):
            d[key] = a["nq_plurality"]
        out[k] = dict(d, leader=a["H"], membership=a["containment"])
    return out


class TestCalibrate(unittest.TestCase):
    def test_known_source_hashes(self):
        root = Path(c.__file__).resolve().parents[1]
        for file, wanted in c.SOURCES.items():
            self.assertEqual(hashlib.sha256((root/file).read_bytes()).hexdigest(), wanted)

    def test_exact_port_on_compatible_inputs(self):
        a, y = synthetic(5, [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3], True)
        b, _ = synthetic(6, [2]*8, True)
        selection, acts = c.fit(a, y, b, TAGS)
        original, old, *_ = v.fit(a, y, b)
        self.assertEqual(selection["cheap"], original["cheap"])
        self.assertEqual(selection["order"], v.reliability(y, a.groups)[0].tolist())
        for label in ("pair/cheap", "veto/cheap"):
            self.assertEqual(selection["thresholds"][label], original["thresholds"][label])
        for label in (*v.BASELINES, "cheap",
                      *[f"{p}/{key}" for p in ("full", "max") for key in a.scores]):
            actual = acts[10]["nq_plurality" if label == "plurality" else label]
            np.testing.assert_equal(old[label], actual)
        for tag in TAGS:
            np.testing.assert_equal(acts[4]["full/e/"+tag], acts[4]["swap/e/"+tag])

    def test_span_normalization_and_articles(self):
        row = ["ＦＯＯ", "Foo", "the", "", "zz zz", "zz", "z", "zz zz zz", "food", "food."]
        d = c.bank(["g"], [row], ["foo zz zz zz"], {})
        np.testing.assert_equal(d.support[0], [0, 1, 0, 0, 1, 1, 0, 1, 0, 0])
        self.assertNotEqual(d.labels[0, 0], d.labels[0, 1])
        self.assertEqual(d.labels[0, 2], 0)
        self.assertAlmostEqual(d.lexical[0, 4, 7], np.log(3))
        y = np.zeros((8, 10))
        y[:6, 0] = 1
        y[-1, 2:4] = 1
        order, mu = c.window.priority(y, np.array([1]*7+[2]))
        np.testing.assert_equal(order[:3], [2, 3, 0])
        self.assertAlmostEqual(mu[0], 3/7)

    def test_no_omitted_scores_or_wrong_prompt(self):
        a, y = synthetic(81, [6, 2, 8, 8, 3, 6, 2])
        b, _ = synthetic(82, [7, 8, 3])
        info, acts = c.fit(a, y, b, TAGS)
        other = deepcopy(b)
        for t in TAGS:
            other.scores["e/"+t][:, info["order"][4:]] += 1.e3
        alt, changed = c.fit(a, y, other, TAGS)
        self.assertEqual(info, alt)
        for label in acts[4]:
            np.testing.assert_equal(acts[4][label], changed[4][label])
            if "/e/" not in label:
                np.testing.assert_equal(acts[10][label], changed[10][label])
        with self.assertRaises(AssertionError):
            c.fit(a, y, a, TAGS)
        with self.assertRaises(AssertionError):
            c.fit(a, np.vstack([y, y[:1]]), b, TAGS)

    def test_paired_metrics_and_reranking(self):
        a, y = synthetic(31, [6, 12, 6, 2, 3, 7, 9, 16])
        b, z = synthetic(32, [5, 10, 7])
        info, acts = c.fit(a, y, b, TAGS)
        c.augment(acts, comparators(acts), TAGS)
        seq = np.asarray(info["order"])
        result = c.evaluate({"em": z}, b.groups, np.ones(len(z), bool), acts, seq, TAGS)
        json.dumps(result, allow_nan=False)
        stats = result["full"]["em"]
        self.assertEqual(result["full"]["groups"], 3)
        for arm in ("q", "b"):
            key = "full/e-full/"+arm
            self.assertAlmostEqual(stats["delta/"+key]["point"],
                                   stats["10/"+key]["point"]-stats["4/"+key]["point"])
            self.assertAlmostEqual(stats["delta/"+key]["point"],
                                   stats["release/"+key]["point"]+stats["rerank/"+key]["point"])
            self.assertAlmostEqual(stats["10/"+key]["point"],
                                   np.mean([stats["10/"+key+"/"+t]["point"] for t in TAGS]))
        rows = np.mean([v.take(z, acts[10]["full/e/"+t]) for t in TAGS], axis=0)
        articles = np.array([rows[b.groups == g].mean() for g in set(b.groups)])*100
        self.assertAlmostEqual(stats["10/full/e"]["point"], articles.mean())
        self.assertAlmostEqual(stats["10/full/e"]["se"], articles.std(ddof=1)/np.sqrt(3))

    def test_replay_rejects_tampering_before_grading(self):
        m, path, p = Mock(), Mock(), Mock()
        p.history, p.labels = np.array([True, False]), np.zeros((2, 10))
        fresh = dict(pins=dict(window="old", main="abc"), actions=dict(e="digest"))
        lock = dict(fresh, job="99127")
        m.sha.return_value = "seal"
        with patch.object(c, "_pins", return_value=fresh["pins"]), \
             patch.object(c, "prepare", return_value=(fresh, p, {})):
            for bad in (dict(lock, pins=dict(window="new")), dict(lock, actions={})):
                path.read_bytes.return_value = json.dumps(bad).encode()
                with self.assertRaises(AssertionError):
                    c._sealed(m, path)
                m.grade.grades.assert_not_called()
            path.read_bytes.return_value = json.dumps(lock).encode()
            c._sealed(m, path)
            p.responses.assert_called_once_with(False)
            m.grade.grades.assert_called_once_with(p.responses.return_value)


if __name__ == "__main__":
    unittest.main()
