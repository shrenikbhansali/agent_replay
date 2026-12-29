"""Within-teacher changes. Axes are fit, student, problem and proposal order."""

import numpy as np

ORDER = ("F", "L", "RF", "RL", "JF", "JL")
MAIN = ("draft", "draft_error", "yes", "bad")
READOUT = MAIN + ("block", "box", "verbose")
TESTS = {
    "original": (0, 1),
    "label": (4, 5),
    "whole": (2, 3),
    "early": (0, 4),
    "late": (5, 1),
}


def values(features, mask, valid_first):
    n = np.asarray(features["draft"]).shape
    assert len(n) == 4 and n[1] == len(ORDER) and n[3] == 2
    mask = np.asarray(mask, bool)
    side = np.asarray(valid_first, bool)[mask]
    assert len(mask) == n[2]
    aims = {}
    rates = {}
    for k in READOUT:
        raw = np.asarray(features[k], float)
        assert raw.shape == n and np.isin(raw, [0, 1]).all()
        for j, arm in enumerate(ORDER):
            rates[arm + "_" + k] = raw[:, j].mean(-1)
        if k not in MAIN:
            continue
        x = raw[:, :, mask]
        z = np.where(side, x[..., 0] - x[..., 1], x[..., 1] - x[..., 0])
        signed = -z if k in ("draft_error", "bad") else z
        f = {name: (signed[:, a] - signed[:, b]) / 2 for name, (a, b) in TESTS.items()}
        f["H"] = f["original"] - f["label"]
        assert np.array_equal(f["early"] + f["late"], f["H"])
        f["half"] = f["H"] - f["original"] / 2
        f["complete"] = f["original"] - f["whole"]
        f["extra"] = f["complete"] - f["H"]
        for tag, v in f.items():
            aims[k + "_" + tag] = v
        for idx, arm in enumerate(ORDER):
            aims[k + "_" + arm + "_rate"] = x[:, idx].mean(-1)
    return aims, rates


def example():
    # Each F student predicts correct first, the L student correct last.
    f = np.array([True, False])
    controls = np.broadcast_to(np.array([0, 1, 1, 0, 1, 0])[None, :, None], (3, 6, 2))
    v = (controls == 0) == f
    z = np.stack([v, ~v], -1)
    x = {k: np.ones_like(z) for k in READOUT}
    x.update(draft=z, draft_error=~z, bad=np.zeros_like(z))
    outcomes, rates = values(x, [True, True], f)
    for field in ("draft", "draft_error"):
        for tag, expected in (
            ("original", 1),
            ("label", -1),
            ("early", 1),
            ("late", 1),
            ("H", 2),
            ("extra", 0),
            ("half", 1.5),
        ):
            assert (outcomes[field + "_" + tag] == expected).all()
    assert (outcomes["yes_H"] == 0).all() and (rates["JF_draft"] == 0.5).all()
    for k in ("draft", "draft_error"):
        x[k][:, 4:] = x[k][:, :2]
    outcomes, _ = values(x, [True, False], f)
    assert (outcomes["draft_H"] == 0).all() and (outcomes["draft_extra"] == 2).all()
    print(
        "Verified single-label and complete reversals, both signs and history additivity."
    )


if __name__ == "__main__":
    example()
