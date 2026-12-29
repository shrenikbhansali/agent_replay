"""Single-operation conflicts in the model-generated proposal pools."""

import json
import numpy as np
import evaluate as ev

DIRECTIONS = ("path", "transfer")
TASKS = ("gsm", "svamp", "tab")


def interval(rows, seed):
    f, n = rows.shape[:2]
    assert f in (1, 3) and n > 0
    table = rows.transpose(1, 0, 2).reshape(n, -1)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(40):
        count = rng.multinomial(n, np.full(n, 1 / n), size=250).astype(float)
        rep = rng.multinomial(f, np.full(f, 1 / f), size=250).astype(float)
        means = (count @ table).reshape(250, f, -1)
        draws.append(100 / (f * n) * np.einsum("ijk,ij->ik", means, rep))
    alpha = 100 / 240
    return np.percentile(np.concatenate(draws), [alpha, 100 - alpha], axis=0).T


def estimates(k, t, x):
    ok = x["filters"]["both_one"]
    expect = {"path": (0, 19, 137), "transfer": (0, 2, 61)}
    n = int(ok.sum())
    assert n == expect[k][TASKS.index(t)]
    if not n:
        return dict(n=0)
    order = ("forkF", "forkL")
    raw = ev.effects(x)
    full = ev.pair(x["choice"], order, ("right_path", "wrong_path"))
    one = ev.pair(x["direct"], order, ("right_path", "wrong_path"))
    assert all(
        np.array_equal(one[c], raw["direct" if c == "C" else "directW"])
        for c in ("C", "W")
    )
    allright = (one["F"] == 1) & (one["L"] == 1)
    fields = dict(
        C=raw["C"],
        W=raw["W"],
        direct=one["C"],
        directW=one["W"],
        next=raw["next"],
        closed=full["C"],
        incorrect=full["W"],
        diff=full["C"] - one["C"],
        diff_wrong=full["W"] - one["W"],
    )
    matrix = np.stack([r[:, ok] for r in fields.values()], axis=-1)
    seed = 731029 + 1000 * TASKS.index(t) + 100 * (1 + DIRECTIONS.index(k))
    ci = interval(matrix, seed)

    def score(a):
        return {"mean": float(100 * a.mean()), "fits": (100 * a.mean(1)).tolist()}

    both = ok & x["filters"]["no_substring"]
    out = {
        name: dict(**score(matrix[..., j]), joint=ci[j].tolist())
        for j, name in enumerate(fields)
    }
    return dict(
        n=n,
        opportunities=matrix.shape[0] * n,
        seed=seed,
        values=out,
        no_substring=int(both.sum()),
        restricted_diff=score(fields["diff"][:, both]) if both.any() else None,
        qualified=int((full["pair"] * allright)[:, ok].sum()),
        mirror=int((full["mirror"] * allright)[:, ok].sum()),
    )


if __name__ == "__main__":
    for k in DIRECTIONS:
        for m in ("o37", "qwen3"):
            for t in TASKS:
                key = f"{k}-{m}-{t}"
                print(json.dumps({key: estimates(k, t, ev.read(key))}, sort_keys=True))
