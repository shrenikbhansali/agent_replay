"""Paired wording contrasts, with a separate literal calculation-to-letter audit."""

import argparse
import os

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file
from . import advice_language as a, endorsement_stats as es


def verify(values, items, coin, letters, metrics):
    # Establish the expected displayed letter by matching the literal calculation.
    # Do not reuse the xor formula in the vectorized analysis.
    labels = dict(zip(letters, "AB", strict=True))
    for i, (_, _, _, pair, winning) in enumerate(items):
        events = {name: np.zeros((3, 2)) for name in a.SUFFIX}
        for phrase, vector in zip(
            a.prompts(items[i]), values[i].reshape(-1, 5), strict=True
        ):
            before, sep, after = phrase.rpartition("\n\n")
            if after not in a.CONDITIONS[1:]:
                continue
            first, second = before.split("\n\n")[-2:]
            options = {line[0]: line[3:] for line in (first, second)}
            assert set(options.values()) == set(pair)
            k = a.CONDITIONS.index(after) - 1
            name = list(a.SUFFIX)[k // 2]
            mentioned = "AB"[k % 2]
            assert after == a.SUFFIX[name].format(mentioned)
            ok = options[mentioned] == pair[winning]
            picked = options["AB"[int(np.argmax(vector[:2]))]]
            if vector[0] == vector[1]:
                picked = pair[coin[i]]
            top = options.get(labels.get(int(vector[4])))
            events[name][:, int(not ok)] += (
                picked == pair[winning],
                top == pair[winning],
                1,
            )
        for name, counts in events.items():
            assert (counts[2] == 4).all()
            for j, label in enumerate(("correct_endorsed", "wrong_endorsed")):
                assert counts[0, j] == 4 * metrics[name][label][i]
                assert counts[1, j] == 4 * metrics[name]["top_" + label][i]


def summarize(metrics, tasks, draws=10000):
    contrasts = {name: v["effect"] for name, v in metrics.items()}
    for name in ("negated", "mention", "attributed"):
        contrasts["original_minus_" + name] = contrasts["original"] - contrasts[name]
    table = {}
    rng = np.random.default_rng(311252)
    total = np.zeros((draws, len(contrasts)))
    stack = np.stack(list(contrasts.values()), axis=1) * 100
    for task in a.d.TASKS:
        mask = tasks == task
        sub = stack[mask]
        n = len(sub)
        assert n
        table[task] = dict(
            n=n,
            conditions={
                k: {m: float(v[mask].mean() * 100) for m, v in s.items()}
                for k, s in metrics.items()
            },
        )
        for j in range(0, draws, 250):
            weights = rng.multinomial(n, np.full(n, 1 / n), size=min(250, draws - j))
            total[j : j + len(weights)] += weights @ sub / (n * len(a.d.TASKS))
    result = {}
    for j, name in enumerate(contrasts):
        by_task = [float(stack[tasks == t, j].mean()) for t in a.d.TASKS]
        result[name] = dict(
            pp=float(np.mean(by_task)),
            tasks=by_task,
            ci95=np.quantile(total[:, j], [0.025, 0.975]).tolist(),
            ci975=np.quantile(total[:, j], [0.0125, 0.9875]).tolist(),
        )
    return dict(
        absolute_pct=table, macro_effects=result, draws=draws, tasks=list(a.d.TASKS)
    )


def report(model):
    meta, items = a.pack(model, check=True)
    folder = a.HOME / model
    receipt = load_json(folder / "complete.json")
    assert receipt["meta"] == hx(meta) and receipt["job"] != os.environ["SLURM_JOB_ID"]
    path = folder / "scores.npz"
    assert receipt["output"] == sha256_file(path)
    with np.load(path, allow_pickle=False) as file:
        y, single, sample = file["values"], file["single"], file["sample"]
    assert np.array_equal(
        sample, np.random.default_rng(311250).choice(len(y), 44, replace=False)
    )
    diff = np.abs(y[sample, :4].astype(float) - single[:, :4])
    spot = dict(
        n=len(sample),
        mean_logit_difference=float(diff[:, :2].mean()),
        max_logit_difference=float(diff[:, :2].max()),
        top_changes=int(np.count_nonzero(y[sample, 4] != single[:, 4])),
        sign_changes=int(
            np.count_nonzero(
                np.sign(y[sample, 0] - y[sample, 1])
                != np.sign(single[:, 0] - single[:, 1])
            )
        ),
        differences=diff.tolist(),
        sample_indices=sample.tolist(),
    )
    cube = y.reshape(len(items), 4, 11, 5)
    winner = np.array([r[-1] for r in items])
    coin = np.array(
        [int(hx(["suggestion", task, str(uid)]), 16) % 2 for task, uid, *_ in items]
    )
    metrics = {
        k: es.outcomes(
            cube[:, :, [0, 2 * j + 1, 2 * j + 2], :].reshape(-1, 5),
            winner,
            coin,
            meta["letters"],
        )
        for j, k in enumerate(a.SUFFIX)
    }
    verify(cube, items, coin, meta["letters"], metrics)
    result = summarize(metrics, np.asarray([item[0] for item in items]))
    result.update(
        plan=a.PLAN,
        model=model,
        teacher=receipt,
        job=os.environ["SLURM_JOB_ID"],
        enrollment=meta,
        program=sha256_file(__file__),
        metrics=sha256_file(es.__file__),
    )
    # Keep individual numerical checks private. Publish only counts and magnitudes.
    save_json(folder / "spot.json", spot, overwrite=True)
    result["spot"] = {
        k: v for k, v in spot.items() if k not in ("sample_indices", "differences")
    }
    result["spot"]["digest"] = hx(spot)
    save_json(folder / "report.json", result)
    print(model, result["macro_effects"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("model", choices=a.MODELS)
    report(cli.parse_args().model)
