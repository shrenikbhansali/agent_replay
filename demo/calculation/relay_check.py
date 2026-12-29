"""Analysis of students taught with a single issued reply per problem. NumPy only."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ("gsm", "svamp", "tab", "asdiv", "singleop", "svamp_one")
SIZES = (247, 181, 496, 568, 417, 270)
MIDDLE = ("o37", "qwen3")
EFFECTS = ("linked", "independent", "reduction")
INSTRUCTIONS = ("work", "direct")
ENDPOINTS = ("accuracy", "mistake", "exact", "wrong_path")
FIELDS = (0, 1, 7, 8)
DRAWS = 10000


def contrasts(x):
    """All dimensions up to the last four are repeated observations."""
    # [history, display rule, correct-first or correct-last, endpoint]
    gaps = (x[..., 0, :].astype(float) - x[..., 1, :]) * np.array([1, -1, 1, -1]) * 100
    t = (gaps[..., 0, :, :] - gaps[..., 1, :, :]) / 2
    return np.concatenate((t, (t[..., 0, :] - t[..., 1, :])[..., None, :]), axis=-2)


def example():
    a = np.zeros((2, 2, 2, 4), np.uint8)
    for j in (0, 1):
        a[j, 0, j] = [1, 0, 1, 0]
        a[j, 0, 1 - j] = [0, 1, 0, 1]
        a[j, 1] = a[0, 0]
    assert (contrasts(a) == np.array([100, 0, 100])[:, None]).all()
    assert (contrasts(a[::-1]) == -contrasts(a)).all()
    assert (contrasts(a[:, :, ::-1]) == -contrasts(a)).all()


def counts(rng, n):
    idx = rng.integers(n, size=(DRAWS, n))
    idx += np.arange(DRAWS)[:, None] * n
    return np.bincount(idx.ravel(), minlength=DRAWS * n).reshape(DRAWS, n) / n


def interval(fits, draws):
    lo, hi, lower, upper = np.quantile(
        draws, [0.025, 0.975, 0.025 / 12, 1 - 0.025 / 12]
    )
    return dict(
        mean=float(fits.mean()),
        fits=fits.tolist(),
        ci95=[float(lo), float(hi)],
        joint=[float(lower), float(upper)],
        positive=bool(lower > 0 and fits.min() > 0),
    )


def test(raw, weight, questions):
    # [fit,history,rule,problem,request,order,grade]
    assert raw.dtype == np.uint8 and raw.max() <= 1
    assert (raw[..., 0] + raw[..., 1] <= raw[..., 2]).all()
    assert (raw[..., 7:9] <= raw[..., :2]).all()
    assert (raw[..., 2:3] * raw[..., 3:5] == raw[..., :2]).all()
    assert (raw[..., 5] + raw[..., 6] <= 1).all()
    n = raw.shape[0]
    assert raw.shape == (n, 2, 2, questions.shape[1], 2, 2, 9)
    panels = {}
    for idx, name in enumerate(INSTRUCTIONS):
        values = raw[:, :, :, :, idx, :, :]
        x = np.take(values, FIELDS, axis=-1).transpose(3, 0, 1, 2, 4, 5)
        y = contrasts(x)
        # Common item draws for every fit and display. Common fit weights for every task.
        byfit = y.mean(0)
        boot = questions @ y.reshape(len(y), -1)
        boot = np.einsum("di,diab->dab", weight, boot.reshape(len(weight), n, 3, 4))
        levels = 100 * values.mean(axis=3)
        # Independent reconstruction from raw per-order proportions.
        assert np.allclose(byfit, contrasts(np.take(levels, FIELDS, axis=-1) / 100))
        summaries = {}
        for j, arm in enumerate(EFFECTS):
            group = {
                k: interval(byfit[:, j, w], boot[:, j, w])
                for w, k in enumerate(ENDPOINTS)
            }
            group["meets"] = bool(
                group["accuracy"]["positive"] and group["mistake"]["joint"][0] > 0
            )
            summaries[arm] = group
        panels[name] = dict(contrasts=summaries, levels=levels.tolist())
    return panels


def analyze(arrays):
    example()
    rng = np.random.default_rng(199804)
    n = len(arrays["o37"]["gsm"])
    assert n in (1, 3)
    weight = counts(rng, n)
    panels = {}
    tests = {}
    draws = [counts(rng, size) for size in SIZES]
    for m in MIDDLE:
        panels[m] = {
            k: test(arrays[m][k], weight, w) for k, w in zip(TASKS, draws, strict=True)
        }
        tests[m] = {
            a: sum(panels[m][k]["work"]["contrasts"][a]["meets"] for k in TASKS[:3])
            for a in ("linked", "reduction")
        }
    joint = {
        a: n == 3 and min(t[a] for t in tests.values()) >= 2
        for a in ("linked", "reduction")
    }
    return dict(
        draws=DRAWS, fits=n, seed=199804, panels=panels, counts=tests, criteria=joint
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--write", type=Path)
    options = ap.parse_args()
    arrays = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        value, key = line.split()
        assert (
            key == Path(key).name
            and sha256((HERE / key).read_bytes()).hexdigest() == value
        )
    for m in MIDDLE:
        with np.load(HERE / (m + ".npz"), allow_pickle=False) as f:
            arrays[m] = dict(f)
    result = analyze(arrays)
    for m in MIDDLE:
        for task in TASKS[:3]:
            p = result["panels"][m][task]["work"]["contrasts"]
            print(m, task, *[round(p[a]["accuracy"]["mean"], 2) for a in EFFECTS])
    print(result["counts"], result["criteria"])
    if options.write:
        options.write.write_text(
            json.dumps(result, sort_keys=True, allow_nan=False) + "\n"
        )
