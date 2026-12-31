"""Small synthetic checks. No archive inputs or score generation."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import robust_roles as roles
from rank2.panel import build


def fake_panel(n=12, j=4):
    rng = np.random.default_rng(38172)
    y = np.tile([1, 0, 0, 0], (n, 1))
    scores = rng.integers(0, 3, (n, 4, j))
    texts = [["a", "b", "c", "d"] for i in range(n)]
    texts[0][-1] = "c"
    return build(y, scores, texts, list("abcdef")[:j], np.arange(n)%3).cached()


class Sensitivity(unittest.TestCase):
    def test_positional_union(self):
        a = roles.changed([1, 2, "3", 4], ["1", "2", "4", "3"])
        b = roles.changed([1, 2, "3", 4], [1, 0, 3, 4])
        np.testing.assert_array_equal(a | b, [False, True, True, True])
        with self.assertRaises(ValueError):
            roles.changed([1, 2], [1])

    def test_two_tokenizers(self):
        lens = np.array([[[4096, 3], [4, 4097]], [[8192, 1], [4096, 4096]]])
        np.testing.assert_array_equal(roles.long_slots(lens), [[False, True], [True, False]])
        with self.assertRaises(ValueError):
            roles.long_slots(lens + 1)

    def test_length_blob_authentication(self):
        x = fake_panel()
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "panels").mkdir()
            (root / "measurement").mkdir()
            lengths = np.full(x.y.shape + (2,), 10)
            lengths[0, 1, 1] = 4097
            parts = ["college_math_selection", "college_math_deployment"]
            source = dict(excluded=0, rows_over4096=1)
            for i, tag in enumerate(("q17", "l1")):
                (root / "encoded" / tag).mkdir(parents=True)
                arrays = dict(ref=np.arange(x.y.size).reshape(x.y.shape),
                              offset=np.r_[0, lengths[:, :, i].ravel().cumsum()])
                meta = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
                bank = root / f"{tag}_bank.json"
                bank.write_text(json.dumps({name: dict(arrays=meta) for name in parts}))
                source[tag] = dict(plan=dict(source=roles.sha(bank)))
                for name in parts:
                    np.savez(root / "encoded" / tag / (name + ".npz"), **arrays)
            for name in parts:
                np.savez(root / "panels" / (name + ".npz"), tokens=lengths)
                (root / "measurement" / (name + ".json")).write_text(
                    json.dumps(dict(source=source)))
            with patch.object(roles, "BASE", root), patch.object(roles, "EVIDENCE", root):
                masks, _ = roles.college_groups((x, x))
                self.assertEqual(np.flatnonzero(masks["over4096"][0]).tolist(), [0])
                np.savez(root / "panels" / (parts[0]+".npz"), tokens=lengths+1)
                with self.assertRaisesRegex(ValueError, "token alignment"):
                    roles.college_groups((x, x))

    def test_four_cells_and_subgroup(self):
        p = np.eye(4)
        q = p[[1, 2, 3, 0]]
        u = np.array([[1., 0., 0., .75], [0., 0., .5, 1.], [0., 0., .5, .5]])
        skip = np.array([True, False, False])
        masks = {"subset": (skip, skip), "deployment": (np.zeros(4, bool), skip)}
        out = roles.role_report(masks, u, {"all": np.stack([p]*2), "subset": np.stack([q]*2)})
        self.assertEqual(out["subset"]["excluded_fixed_selection"],
                         dict(zip(roles.NAMES, [1., -.75])))
        x = out["subset"]["gains"]
        self.assertEqual(x["deployment_only"], dict(zip(roles.NAMES, [0., -.25])))
        self.assertEqual(x["both"], dict(zip(roles.NAMES, [-.5, .75])))
        for name in roles.NAMES:
            self.assertAlmostEqual(x["joint_shift"][name], x["selection_shift"][name] +
                                   x["deployment_shift"][name] + x["interaction"][name])
            self.assertEqual(out["deployment"]["gains"]["selection_shift"][name], 0)

    def test_domain_deletion_variance(self):
        p = np.eye(4)
        u = np.array([[1., 0., .5, .5], [1., 0., .2, .2], [0., 1., .2, .2],
                      [0., 1., .5, .5], [1., 0., 0., 0.]])
        domains = {"a": np.arange(5) < 2, "b": np.arange(5) >= 2}
        stats = roles.domain_influence(p, u, domains, 101, draws=145)
        self.assertEqual(stats, roles.domain_influence(p, u, domains, 101, draws=145))
        for key, mask in domains.items():
            rec = stats["domains"][key]
            deleted = np.array([roles.gain(p, np.delete(u, ix, axis=0).mean(0))
                                for ix in combinations(range(len(u)), int(mask.sum()))])
            for i, name in enumerate(roles.NAMES):
                self.assertAlmostEqual(rec["random_deletion_sd"][name], deleted[:, i].std())
                self.assertAlmostEqual(rec["deployment_shift"][name],
                                       roles.gain(p, u[~mask].mean(0)-u.mean(0))[i])
            self.assertEqual(rec["max_tail"][roles.NAMES[1]], 1.)

    def test_exposure_by_enumeration(self):
        t = fake_panel(3)
        k = 2
        flags = np.array([[False]*4, [False, False, True, False], [True]*4])
        p = np.eye(4)
        u = roles.utility(t.y, t.s, k)
        report = roles.exposure(t, u, k, p, flags)
        draws = {True: [], False: []}
        for i in range(len(t.y)):
            for ix in combinations(range(4), k):
                s = t.s[i, list(ix)]
                top = s == s.max(0)
                y = t.y[i, list(ix)]
                draws[flags[i, list(ix)].any()].append(y @ top / top.sum(0))
        self.assertAlmostEqual(report["probability"], len(draws[True])/18)
        for mode, label in [(True, "with_long"), (False, "without_long")]:
            want = roles.gain(p, np.mean(draws[mode], axis=0))
            np.testing.assert_allclose(list(report[label].values()), want, atol=1e-13)
        empty = roles.exposure(t, u, k, p, np.zeros_like(flags))
        self.assertIsNone(empty["with_long"])
        self.assertEqual(empty["max_shift_historical_only"], dict.fromkeys(roles.NAMES, 0.))

    def test_stratified_samples(self):
        x = fake_panel()
        flag = np.arange(12) < 4
        idx = roles.bootstrap_rosters(np.random.default_rng(12), x.strata, [flag], 50)
        self.assertTrue((flag[idx] == flag).all())
        self.assertTrue((x.strata[idx] == x.strata).all())
        self.assertTrue(len(np.unique(idx[0])) < 12)

    def test_bank_replay_and_bootstrap(self):
        from rank2.replay import METHODS
        x = fake_panel()
        k = 4
        u = roles.utility(x.y, x.s, k)
        masks = {"domain": (x.strata == 0, x.strata == 0),
                 "rare": (np.zeros(12, bool), np.arange(12) == 0)}
        with patch.object(roles, "PERMS", 4), patch.object(roles, "LABS", 16):
            samples = []
            for h in range(8):
                b = roles.bank(x, k, 130 + h*10, roles.PERMS)
                samples.append(b.runs(192, 131 + h*10, roles.LABS)[0, :, :, 0])
            order = [METHODS.index(m) for m in roles.METHODS]
            freq = roles.probability(np.concatenate(samples)[:, order], 4)
            methods = {m: dict(freq=w.tolist(), utility=w@u.mean(0))
                       for w, m in zip(freq, roles.METHODS)}
            contrasts = {name: dict(gain=v)
                         for name, v in roles.named(roles.gain(freq, u.mean(0))).items()}
            main = dict(seed=30, replicates=8, episodes={"192": 8*roles.LABS},
                        permutations=roles.PERMS, estimates={"192": dict(methods=methods,
                                                                         contrasts=contrasts)})
            probs, selection, worst = roles.points(x, k, u, masks, main)
            self.assertEqual(set(selection), {"all", "domain"})
            np.testing.assert_equal(probs["all"].mean(0), freq)
            boot = roles.bootstrap(x, x, k, u, masks, 7117, freq, banks=2, outer=4, inner=8)
            self.assertEqual(set(boot["freq95"]), set(selection))
            self.assertNotIn("conditional_excluded", boot["gains95"]["rare"])
            for bounds in boot["gains95"]["rare"]["selection_shift"].values():
                self.assertEqual(bounds, [0., 0.])
            json.dumps([boot, selection, worst], allow_nan=False)
            with self.assertRaises(ValueError):
                roles.verify_main(main, np.zeros_like(freq), u.mean(0))


if __name__ == "__main__":
    unittest.main()
