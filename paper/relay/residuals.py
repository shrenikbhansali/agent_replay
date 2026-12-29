"""After review, distinguish sampling questions from training another student.

Use the submitted grade arrays only. Condition on the three observed fits and
resample only test problems. For an empirical zero-centered reference, subtract
each fit's observed signed effect from each resampled signed effect before taking
magnitudes. This estimates a question-sampling scale conditional on the observed
fits. It cannot identify retraining noise or support an equivalence claim.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

FILE = Path(__file__).resolve().parent.parent / "calculation" / "channels.zip"
TASKS = ["gsm", "svamp", "tab"]
DRAW = 10000
ARMS = ["Linked", "FreshTies", "FreshSingles", "Independent"]


def diagnose():
    counts = np.zeros((2, 2, 4), int)
    outcomes = []
    extra = []
    with ZipFile(FILE) as z:
        for m in ("o37", "qwen3"):
            with np.load(BytesIO(z.read(m + ".npz")), allow_pickle=False) as data:
                log = data["assignments"].astype(int)
                # Shared item order, correctness and coins across histories.
                assert np.array_equal(log[:, 0, :, :4], log[:, 1, :, :4])
                x, y, top = log[:, 0, :, :3].transpose(2, 0, 1)
                for j, status in enumerate((log[..., 4] >= 0, log[..., 5] == 1)):
                    for k, where in enumerate((top == y, top != y)):
                        mask = where & (x + y == 1)
                        a, b = status.transpose(1, 0, 2)[:, mask]
                        counts[j, k] += np.bincount(
                            2 * (~a).astype(int) + (~b).astype(int), minlength=4
                        )
                for task in TASKS:
                    # [fit, lettering, rule, problem, correct position]
                    hits = data[task][:, :, :, :, 0, :, 0].astype(float)
                    both = hits.min(-1).mean(-1)
                    either = hits.max(-1).mean(-1)
                    switches = either - both
                    mean = hits.mean((-1, -2))
                    gap = np.abs(np.diff(hits.mean(-2), axis=-1)[..., 0])
                    assert np.allclose(mean, both + switches / 2)
                    assert (gap <= switches + 1e-10).all()
                    outcomes.append(
                        np.stack([both, switches, 1 - either, mean, gap], -1)
                    )
                for tasks in (TASKS, ["asdiv", "singleop", "svamp_one"]):
                    rows = []
                    for task in tasks:
                        x = data[task][..., :3].astype(float).mean(3)
                        gap = x[..., 0, 0] - x[..., 1, 0]
                        t = 50 * (gap[:, 0] - gap[:, 1])
                        rows.append(
                            np.stack(
                                [
                                    t.mean(0),
                                    np.abs(t).mean(0),
                                    x[..., 0].mean((0, 1, 4)) * 100,
                                    x[..., 2].mean((0, 1, 4)) * 100,
                                ],
                                -1,
                            )
                        )
                    extra.append(np.mean(rows, 0))
    # Rows in each block condition on correct first / second.
    print("Both, AB only, BA only, neither. Before and after trim.")
    print(counts)
    assert (counts.sum(-1) == [2274, 2334]).all()
    assert (counts[0, :, :2].sum(-1) == [1667, 929]).all()
    assert (counts[0, :, [0, 2]].sum(0) == [1154, 1542]).all()
    q = np.array(outcomes) * 100
    print(
        "Both correct, switch correctness, both miss, accuracy, absolute placement gap"
    )
    for label, row in zip(ARMS, q.mean((0, 1, 2))):
        print(label, row.round(3))
    print("Independent - Linked. Gains across 36 comparisons")
    print(((q[:, :, :, 3] - q[:, :, :, 0]) > 1e-7).sum((0, 1, 2)))
    print("Both orders correct by direction and task, Linked and Independent")
    print(q.mean((1, 2))[:, [0, 3], 0].round(3))
    extra = np.array(extra).reshape(2, 2, 4, 2, 4).mean(0)
    print(
        "Signed T, absolute T, accuracy, well-formed. Equal tasks, teachers and fits."
    )
    for k, label in enumerate(("Primary", "One operation")):
        for arm in (0, 3):
            print(label, ARMS[arm], "work then direct", extra[k, arm].round(3))


def check():
    assert (
        sha256(FILE.read_bytes()).hexdigest()
        == "3f43f26b56802a1a8b0fc00c5df5bfe7f1a726011b2e33a4f51143e0d09ccbd2"
    )
    diagnose()
    rng = np.random.default_rng(20261229)
    rates, signed, centered = [], [], []
    with ZipFile(FILE) as z:
        for m in ["o37", "qwen3"]:
            with np.load(BytesIO(z.read(m + ".npz")), allow_pickle=False) as data:
                for task in TASKS:
                    # Fit, history, arm, problem, correct position, grade
                    x = data[task][:, :, :, :, 0].astype(float)
                    valid = x[..., 2]
                    corr = x[..., 0]
                    error = x[..., 1]
                    other = valid - corr - error
                    assert other.min() >= 0 and (valid <= 1).all()
                    rates.append(
                        np.stack(
                            [corr, error, other, 1 - valid, x[..., 7] + x[..., 8]], -1
                        ).mean((0, 1, 3, 4))
                    )
                    gap = (x[..., 0, :2] - x[..., 1, :2]) * np.array([1.0, -1.0])
                    t = 50 * (gap[:, 0] - gap[:, 1])
                    n = t.shape[2]
                    signed.append(t.mean(2))
                    w = rng.multinomial(n, np.full(n, 1 / n), size=DRAW) / n
                    resampled = np.einsum("dn,fank->dfak", w, t, optimize=True)
                    centered.append(np.abs(resampled - t.mean(2)).mean(1))
    means = np.mean(rates, 0) * 100
    assert np.allclose(means[:, :4].sum(1), 100)
    signed = np.array(signed)
    actual = np.abs(signed).mean((0, 1))
    assert np.allclose(
        actual[[0, 3]], [[28.47249, 21.10529], [4.37334, 3.10695]], atol=0.0001
    )
    assert np.array_equal(
        np.abs(signed * np.array([-1, 1, -1])[None, :, None, None]), np.abs(signed)
    )
    print(
        "Equal cells. Correct, predicted mistake, other valid, invalid, exact trace of either."
    )
    for name, vec in zip(ARMS, means):
        print(name, *np.round(vec, 2))
    print("Actual |T|, mean and 2.5%, 97.5% of centered question reference, pp.")
    for arm in [0, 3]:
        for k, name in enumerate(["accuracy", "mistake"]):
            # Question permutations are aligned within a teacher/task, not assumed
            # comparable between families. Summarize each of the six references
            # separately and average their means. No joint quantile across tasks.
            z = np.array(centered)[:, :, arm, k]
            print(ARMS[arm], name, "mean", np.round([actual[arm, k], z.mean()], 3))
            print("By direction then task, observed, reference, lower, upper")
            print(
                np.column_stack(
                    (
                        np.abs(signed[:, :, arm, k]).mean(1),
                        z.mean(1),
                        np.quantile(z, [0.025, 0.975], axis=1).T,
                    )
                ).round(3)
            )
    print("Independent signed effects by student, fit and outcome, equal tasks")
    print(signed.reshape(2, 3, 3, 4, 2).mean(1)[:, :, 3].round(2))


if __name__ == "__main__":
    check()
