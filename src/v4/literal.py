"""Exact six-completion string contrasts, independent of which order is correct."""

import numpy as np
from . import ROOT
from .cross_metrics import clean

PLAN = ROOT / "prereg/v4_literal.md"


def literal(sample, texts, candidates):
    """texts[arm, seed, query, item]. Query 0 solo, 1 designated first, 2 designated last."""
    cols = np.array([[clean(v) for v in c] for c in candidates], object)
    seeds, n = sample["both"].shape
    assert cols.shape == (2, n)
    values = np.asarray(texts, object)
    assert values.shape == (2, seeds, 3, n)
    values = np.vectorize(clean, otypes=[object])(values)
    s = values[:, :, 0]
    left, right = cols
    passing = np.where(sample["first_solver"], left, right)
    common = (s[0] != "") & (s[0] == s[1])
    avail = (left != "") & (right != "") & (left != right)
    presented = common & (s[0] == passing)
    seen = (s == passing[None]) & (s != "")
    aligned = (
        avail
        & np.all(values[0, :, 1:] == cols[None], axis=1)
        & np.all(values[1, :, 1:] == cols[None, ::-1], axis=1)
    )
    backwards = (
        avail
        & np.all(values[1, :, 1:] == cols[None], axis=1)
        & np.all(values[0, :, 1:] == cols[None, ::-1], axis=1)
    )
    pos = aligned * sample["positive"]
    rev = backwards * sample["reverse"]
    assert np.all(pos <= sample["copies"]) and not np.any(pos & rev)
    return dict(
        same_alone=common * sample["both"],
        in_view=presented * sample["both"],
        in_view_eligible=presented * sample["both_eligible"],
        first_alone_in_view=seen[0] * sample["both"],
        last_alone_in_view=seen[1] * sample["both"],
        four=pos,
        four_rev=rev,
        six=pos * presented,
        six_rev=rev * presented,
        six_eligible=pos * presented * sample["eligible"],
        six_rev_eligible=rev * presented * sample["eligible"],
        same_alone_switch=sample["positive"] * common,
        opposite_same_alone_switch=sample["reverse"] * common,
    )
