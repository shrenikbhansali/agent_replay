"""Do not attribute the effect of thinning response styles to full RM-Bench."""

import argparse
from itertools import permutations
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import transfer_feedback as cross, style_results as saved, ROOT
import style
import feedback
import rectangle


def analyze(w, z, alternatives, strict):
    n, h, _, _ = w.shape
    total = 3 if strict else 6
    scale = w // 2 if strict else w
    assert not strict or np.array_equal(w, 2 * scale)
    p = np.stack(
        [scale[:, :, np.arange(3), alt].sum(-1) for alt in alternatives], axis=1
    )
    assert p.shape == (n, len(alternatives), h)
    assert np.array_equal(3 * p.sum(1), len(alternatives) * scale.sum((2, 3)))
    if len(alternatives) == 3:
        assert np.array_equal(p, style.triple(scale).transpose(0, 2, 1))
    data = [feedback.row(v, total) for v in p]
    means, gaps, var = [np.array(part) for part in zip(*data, strict=True)]
    expected = w.mean((2, 3)) / 2
    for a in range(h):
        np.testing.assert_allclose(expected, means[:, 0, a, :], atol=1e-12, rtol=0)
    shifts = gaps[:, 2] - gaps[:, 1]
    if len(alternatives) == 6:
        rect = np.stack(
            [
                rectangle.squared(v.transpose(1, 2, 0), [True] * 3, total // 3)[0]
                for v in scale
            ]
        )
        np.testing.assert_allclose(shifts, rect, atol=1e-12, rtol=0)
        if strict:
            assert shifts.min() > -1e-12

    def summarize(selection):
        d = shifts[selection]
        contrast = d.mean(0)
        out = feedback.summary(gaps[selection].mean(0), expected[selection].mean(0))
        assert out["positive"] == int((contrast > 1e-11).sum())
        assert out["negative"] == int((contrast < -1e-11).sum())
        return dict(
            n=int(len(d)),
            rows_negative=int((d.min((1, 2)) < -1e-11).sum()),
            rows_positive=int((d.max((1, 2)) > 1e-11).sum()),
            negative_comparisons=int((d < -1e-11).sum()),
            positive_comparisons=int((d > 1e-11).sum()),
            **out,
        )

    domains = {v: summarize(z == i) for i, v in enumerate(style.DOMAINS)}
    macro = np.mean([gaps[z == i].mean(0) for i in range(4)], 0)
    full = np.mean([expected[z == i].mean(0) for i in range(4)], 0)
    return dict(
        domains=domains,
        rows_negative=int((shifts.min((1, 2)) < -1e-11).sum()),
        negative_comparisons=int((shifts < -1e-11).sum()),
        rows_positive=int((shifts.max((1, 2)) > 1e-11).sum()),
        full=full.tolist(),
        mean=feedback.summary(macro, full),
    )


def report():
    assert sha256_file(ROOT / "prereg/v4_one_bit_boundaries.md") == cross.PLAN
    file = saved.PUBLIC / "style.json"
    source = load_json(file)
    assert source["raw"] == saved.RMB
    x = []
    for k in saved.SUBJECTS:
        val, info = saved.runs.evidence(k, "rmb", verify=True)
        h = dict(info["config"])
        h["program_sha256"] = h.pop("code")
        info["config"] = h
        assert info == source["sources"][k]
        x.append(val["rmb"])
    x = np.stack(x, axis=1)
    keep, z, _, _ = style.cohort(saved.rmb())
    assert x.shape == (1327, 3, 6) and keep.all()
    studies = {}
    for mode, original in (("strict", "main"), ("half", "half")):
        w, ties = style.grid(x, mode)
        studies[mode] = {}
        for name, alts in (
            ("all", list(permutations(range(3)))),
            ("balanced", style.swaps()),
        ):
            result = analyze(w, z, alts, mode == "strict")
            np.testing.assert_allclose(
                result["full"],
                source["tables"][original]["score"]["grid"],
                rtol=0,
                atol=1e-12,
            )
            print(mode, name, result["rows_negative"], result["mean"]["average"])
            studies[mode][name] = result
    return dict(
        studies=studies,
        ties=ties.sum((0, 2, 3)).tolist(),
        models=list(saved.SUBJECTS),
        plan=cross.PLAN,
        inputs=[
            sha256_file(f)
            for f in [
                file,
                __file__,
                style.__file__,
                feedback.__file__,
                rectangle.__file__,
            ]
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    result = report()
    target = cross.OUT / "style.json"
    if a.check or target.exists():
        assert load_json(target) == result
    else:
        save_json(target, result)
    print("verified", sha256_file(target))
