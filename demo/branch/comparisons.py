"""Contrasts have unit scale. The interaction is Logged - Draw - Restore + Whole."""

import numpy as np


def histories(arms, metric, truth, seeds, draws, record):
    pairs = [
        ("Restore", "Whole"),
        ("Logged", "Whole"),
        ("Logged", "Restore"),
        ("Draw", "Whole"),
        ("Shared", "Logged"),
        ("Shared", "Draw"),
        ("Shared", "Whole"),
    ]
    out = {}
    for a, b in pairs:
        if not {a, b} <= set(arms):
            continue
        i, j = arms.index(a), arms.index(b)

        def diff(x):
            u = x[..., i, :] - x[..., j, :]
            return np.concatenate(
                [u, np.abs(x[..., i, 3:4]) - np.abs(x[..., j, 3:4])], axis=-1
            )

        vals = [diff(x) for x in (truth, draws, seeds)]
        out[a + "_" + b] = {
            key: record(*(v[..., k] for v in vals))
            for k, key in enumerate([*metric, "absolute"])
        }
    if {"Logged", "Draw", "Restore", "Whole"} <= set(arms):
        a, b, c, d = map(arms.index, ["Logged", "Draw", "Restore", "Whole"])

        def interaction(x):
            return (x[..., a, :] - x[..., b, :]) - (x[..., c, :] - x[..., d, :])

        vals = [interaction(x) for x in (truth, draws, seeds)]
        out["interaction"] = {
            key: record(*(v[..., k] for v in vals)) for k, key in enumerate(metric)
        }
    return out
