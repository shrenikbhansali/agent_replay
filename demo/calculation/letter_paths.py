"""Same-question trajectories under the four upstream treatments."""

from pathlib import Path
import json
import numpy as np
import letter_effects as letter

TASKS = ("gsm", "svamp", "tab")
PAIRS = {"total": (0, 3), "first": (0, 1), "second": (2, 3)}


def same_question(x):
    # seed, conflict, AB/Match/Other/BA, correct-first/last, grade
    assert x.shape[0] in (1, 3) and x.shape[2:] == (4, 2, 4)
    assert np.isin(x, (0, 1)).all() and (x[..., 2:] <= x[..., :2]).all()
    assert (x[..., :2].sum(-1) <= 1).all()
    answer = {}
    for offset in (0, 2):
        for rev in (False, True):
            name = ("result" if not offset else "path") + ("_reverse" if rev else "")
            masks = {}
            for tag, (i, j) in PAIRS.items():
                a, b = (x[:, :, j], x[:, :, i]) if rev else (x[:, :, i], x[:, :, j])
                masks[tag] = (
                    a[:, :, 0, offset]
                    * a[:, :, 1, offset + 1]
                    * b[:, :, 0, offset + 1]
                    * b[:, :, 1, offset]
                ).astype(bool)
            masks["both"] = masks["first"] & masks["second"]
            assert np.all(masks["both"] <= masks["total"])
            answer[name] = {
                k: dict(
                    per=v.sum(1).astype(int).tolist(),
                    total=int(v.sum()),
                    any=int(v.any(0).sum()),
                    every=int(v.all(0).sum()),
                )
                for k, v in masks.items()
            }
    return answer


def summarize(x, task, n=10000):
    cells = x[..., 2:].transpose(0, 1, 2, 4, 3).reshape(*x.shape[:2], 16)
    seed = 268000 + TASKS.index(task)
    estimates = letter.bands(
        cells, lambda z: letter.estimates(z, (1, 1)), np.random.default_rng(seed), n
    )
    return dict(
        seed=seed,
        samples=n,
        n=x.shape[1],
        fits=x.shape[0],
        events=same_question(x),
        contrast=estimates,
    )


def example():
    a = np.zeros((3, 8, 4, 2, 4), np.uint8)
    for i in (0, 1, 2, 3):
        b = int(i in (1, 3))
        a[:, :, i, b] = [1, 0, 1, 0]
        a[:, :, i, 1 - b] = [0, 1, 0, 1]
    out = summarize(a, "gsm", 100)
    assert out["contrast"]["correct_matched"]["mean"] == 100
    assert out["contrast"]["error_raw"]["mean"] == 100
    assert out["events"]["path"]["both"]["every"] == 8
    a[1, 4, 0, 0, 2] = 0
    events = same_question(a[:, :, :, ::-1])
    assert events["path_reverse"]["both"]["every"] == 7
    assert events["result_reverse"]["both"]["every"] == 8
    assert events["path"]["total"]["any"] == 0
    print("Verified all-cell calculation trajectories and their mirror.")


def main():
    base = Path(__file__).resolve().parent
    example()
    book = json.loads((base / "decisions.json").read_bytes())
    for key in sorted(book["letters"]):
        for task in TASKS:
            with np.load(base / (key + "-" + task + ".npz"), allow_pickle=False) as f:
                doc = summarize(f["choices"], task)
            events = doc["events"]
            print(
                key,
                task,
                *[
                    round(doc["contrast"][k]["mean"], 2)
                    for k in (
                        "correct_raw",
                        "error_raw",
                        "correct_matched",
                        "error_matched",
                    )
                ],
                *[
                    events[g]["total"]["total"]
                    for g in ("result", "result_reverse", "path", "path_reverse")
                ],
            )


if __name__ == "__main__":
    main()
