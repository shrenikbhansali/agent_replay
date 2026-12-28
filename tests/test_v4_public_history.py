"""Exercise the archive and the independent report without any private generations."""

from importlib import import_module
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from v4 import history_run as run, report_histories as report
from tiebench import load_json


class PublicHistory(TestCase):
    def test_enrolled(self):
        for k in run.READERS:
            for seed in run.SEEDS:
                data = load_json(run.prepared(k, seed))
                self.assertEqual(data["seed"], seed)
                self.assertEqual(data["reader"], k)
                a = data["arms"]
                self.assertEqual(a["Whole"]["mask"], a["Restore"]["mask"])
                self.assertEqual(a["Whole"]["history"], a["Restore"]["history"])
                self.assertEqual(
                    (a["Shared"]["changed"], a["Whole"]["changed"]), (753, 0)
                )
                self.assertGreater(a["Whole"]["mask"]["over_8192"], 0)

    def test_archive_statistics(self):
        rng = np.random.default_rng(109)
        mask = np.array([True] * 13 + [False] * 3)
        all_arms = ["Logged", "Draw", *run.NEW]
        fields = [
            "pass",
            "copy",
            "number",
            "missing",
            "length",
            "capped",
            "winner_copy",
            "any_copy",
        ]
        with TemporaryDirectory() as d, patch.object(
            sys, "path", [d, *sys.path]
        ), patch.dict(sys.modules):
            with ZipFile(run.ARCHIVE) as z:
                z.extractall(d)
            for key in ("comparisons", "mechanics"):
                sys.modules.pop(key, None)
            m = import_module("mechanics")
            for n in [1, 3]:
                for arms in [all_arms, ["Restore", "Whole"]]:
                    raw = {
                        arm: {
                            k: rng.integers(2, size=(n, len(mask), 3)).astype(float)
                            for k in fields
                        }
                        for arm in arms
                    }
                    tab = m.panel(raw, mask, "pass")
                    report.verify(tab, raw, "pass", mask)
                    # A changed sign cannot pass the independent paired check.
                    row = tab["history"]["Restore_Whole"]["gap"]
                    row["estimate"] += 0.1
                    with self.assertRaises(AssertionError):
                        report.verify(tab, raw, "pass", mask)
