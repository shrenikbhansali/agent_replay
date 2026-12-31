"""Grade unrestricted generations and compare equal contexts across training histories."""

import os
import sys
from pathlib import Path
import numpy as np
from tiebench import hx, sha256_file
from . import recombine as r
from .award_data import read, store
from .award_screen import summary


def check(stage, k, arm, sd, rows):
    folder = r.locate(stage, k, arm, sd)
    final = read(folder / "complete.json")
    meta = final["meta"]
    fixture = read(r.HOME / "fixture.json")
    assert meta == dict(
        config=r.config(),
        stage=stage,
        key=k,
        arm=arm,
        seed=sd,
        adapter=r.adapter(k, arm, sd)[1],
        prompts=fixture["prompts"][stage][k],
    )
    answers = []
    for j in range(0, len(rows), 192):
        v = read(folder / f"{j}.json")
        assert v["meta"] == meta
        answers.extend(v["answers"])
    assert hx(answers) == final["digest"] and [a["id"] for a in answers] == list(
        range(len(rows))
    )
    kinds = [r.classify(a, opts) for a, (_, opts) in zip(answers, rows, strict=True)]
    return np.array(kinds).reshape(-1, 3, 4), dict(
        job=final["job"],
        digest=final["digest"],
        adapter=meta["adapter"],
        capped=sum(not a["ended"] for a in answers),
    )


def metrics(x):
    # axes: fitted seed, problem, location, instruction. Preserve within-group pairing.
    assert x.ndim == 4 and x.shape[2:] == (3, 4)
    views = {}
    for i, j in enumerate(r.LEVELS):
        v = x[:, :, i, :]
        s = (v == "12").astype(float)
        t = (v == "21").astype(float)
        views[str(j)] = dict(
            source12=s.mean(-1),
            error12_on21=s[:, :, 2],
            correct12=s[:, :, 1],
            correct21=t[:, :, 2],
            both_mixed=s[:, :, 1] * t[:, :, 2],
            both_copy=((v[:, :, 0] == "11") & (v[:, :, 3] == "22")).astype(float),
            instruction12=s[:, :, 1] - s[:, :, 2],
            instruction21=t[:, :, 2] - t[:, :, 1],
        )
    return views


def evaluate(stage, k, rows):
    outcomes = {}
    absolute = {}
    receipts = {}
    for arm in ("base",) + r.tb.ARMS:
        vals = []
        seeds = (
            (0,)
            if arm == "base"
            else (r.tb.SEEDS[:1] if stage == "pilot" else r.tb.SEEDS[1:])
        )
        for sd in seeds:
            value, rec = check(stage, k, arm, sd, rows)
            vals.append(value)
            receipts[f"{arm}-{sd}"] = rec
        x = np.stack(vals)
        outcomes[arm] = metrics(x)
        absolute[arm] = {
            str(j): dict(
                counts={
                    inst: {
                        label: int((x[:, :, i, ii] == label).sum())
                        for label in (*r.ASSIGN, "other", "invalid")
                    }
                    for ii, inst in enumerate(r.ASSIGN)
                },
                n=x.shape[0] * x.shape[1],
                pp={
                    label: 100 * float(a.mean())
                    for label, a in outcomes[arm][str(j)].items()
                },
                instruction={
                    key: summary(outcomes[arm][str(j)][key])
                    for key in ("instruction12", "instruction21")
                },
            )
            for i, j in enumerate(r.LEVELS)
        }
    effects = {}
    for state in r.tb.STATES:
        orig, new = [outcomes[state + "-" + str(a)] for a in (0, 1)]
        delta = {z: {key: new[z][key] - orig[z][key] for key in orig[z]} for z in orig}
        delta["6_minus_neighbors"] = {
            t: delta["6"][t] - 0.5 * (delta["5"][t] + delta["7"][t]) for t in delta["6"]
        }
        effects[state] = {
            z: {key: summary(y) for key, y in data.items()} for z, data in delta.items()
        }
    return dict(
        receipts=receipts,
        absolute=absolute,
        effects=effects,
        primary=effects["live"]["6"]["source12"],
    )


def main(stage):
    os.umask(0o077)
    rows = r.tasks(stage)
    outputs = {k: evaluate(stage, k, rows) for k in r.KEYS}
    primary = {k: x["primary"] for k, x in outputs.items()}
    expand = stage == "pilot" and any(abs(v["pp"]) >= 5 for v in primary.values())
    store(
        r.HOME / f"{stage}.json",
        dict(
            stage=stage,
            models=outputs,
            expand=expand,
            n=len(rows) // 12,
            script=sha256_file(Path(__file__)),
            config=r.config(),
            job=os.environ["SLURM_JOB_ID"],
        ),
    )
    print(primary, "expand", expand)


if __name__ == "__main__":
    main(sys.argv[1])
