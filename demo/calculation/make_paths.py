"""Compute the retrospective path counts before the complete chooser export."""

# ruff: noqa: E402
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from v4 import letter_report as base
from tiebench import load_json, save_json, sha256_file

sys.modules["letter_effects"] = base.analysis
import letter_paths as lp

PLAN = "10c2ee104ad163cf7c571bf428433d92c6755ab00412c8617a7618682d0cff37"


def arrays(data):
    return np.stack(
        [
            np.stack(
                [
                    np.stack(
                        [
                            data[a][k + "_" + str(i)]
                            for k in ("value", "wrong", "true_steps", "false_steps")
                        ],
                        -1,
                    )
                    for i in range(2)
                ],
                -2,
            )
            for a in base.d.ARMS
        ],
        -3,
    )


def make(n, verify=False):
    assert PLAN == sha256_file(ROOT / "prereg/v4_letter_paths.md")
    lp.example()
    entries = {}
    refs = {}
    for m in base.d.c.MAINS:
        for r in base.d.p.WRITERS:
            name = m + "_" + r
            file = base.d.DIR / "summary" / f"{name}_{n}.json"
            other = load_json(file)
            ref = other["chain"]
            assert ref["signs"] == [1, 1]
            x, k = base.collected(m, r, n)
            assert ref == k
            values = {}
            for task, z in x.items():
                rows = arrays(z)
                values[task] = lp.summarize(rows, task)
                for field, endpoint, sign in (
                    (0, "correct_raw", 1),
                    (1, "error_raw", -1),
                ):
                    a = rows[..., field].astype(float)
                    b = (a[:, :, :, 0] - a[:, :, :, 1]) * sign
                    assert np.isclose(
                        np.mean(b[:, :, 0] - b[:, :, 3]) * 50,
                        other["panels"][task]["contrast"][endpoint]["mean"],
                    )
                v = values[task]["events"]
                print(
                    name,
                    task,
                    *[
                        v[a]["total"]["total"]
                        for a in ("result", "result_reverse", "path", "path_reverse")
                    ],
                )
            entries[name] = values
            refs[name] = sha256_file(file)
    target = base.d.DIR / "paths" / f"full_{n}.json"
    rec = dict(
        plan=PLAN,
        n=n,
        parser=sha256_file(__file__),
        metrics=sha256_file(lp.__file__),
        estimator=sha256_file(base.analysis.__file__),
        sources=refs,
        measurements=entries,
    )
    if not verify and not target.exists():
        save_json(target, rec)
    assert load_json(target) == rec


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("n", choices=(1, 3), type=int)
    p.add_argument("--verify", action="store_true")
    make(**vars(p.parse_args()))
