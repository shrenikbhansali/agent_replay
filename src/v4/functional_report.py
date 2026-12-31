"""Execute every distinct terminated function in the isolated guest on all inputs."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import numpy as np
from tiebench import sha256_file, hx
from . import functional_transfer as f, recombine_sensitivity as sem
from .award_bank import clean
from .award_data import read, store
from .award_screen import summary

GUIDES = ("permissive", "syntax")


def source():
    return dict(
        analysis=sha256_file(Path(__file__)),
        guest=sha256_file(sem.runner.__file__),
        check=sha256_file(sem.__file__),
        generator=f.source(),
    )


def measure(items, tasks):
    assert len(items) == len(tasks)

    def code(x):
        return clean(x["raw"]) if x["ended"] else ""

    unique = sorted(set(map(code, items)) - {""})
    with ThreadPoolExecutor(4) as pool:
        programs = dict(zip(unique, pool.map(sem.behavior, unique), strict=True))
    out = []
    for i, (x, (_, options)) in enumerate(zip(items, tasks, strict=True)):
        v = programs.get(code(x))
        expected = options[i % 4]
        n = (
            sum(a == b for a, b in zip(v, expected, strict=True))
            if v is not None
            else 0
        )
        label = options.index(v) if v in options else 4
        out.append(
            [
                int(v == expected),
                int(v is None),
                int(not x["ended"]),
                int(label in (0, 3)),
                n / 12,
                label,
            ]
        )
    return out


def features(x):
    # shape: group, guide, physical order, source instruction, field
    y = x[:, :, :, 1:3]
    correct = y[..., 0]
    whole = x[:, :, :, [0, 3], 0]

    def avg(a):
        return a.mean(axis=(-2, -1))

    return dict(
        mixed=avg(correct),
        whole=avg(whole),
        specific=avg(correct) - avg(whole),
        mixed_invalid=avg(y[..., 1]),
        mixed_cap=avg(y[..., 2]),
        mixed_copy=avg(y[..., 3]),
        mixed_values=avg(y[..., 4]),
        both_instructions=correct.prod(axis=3).mean(axis=2),
        both_orders=correct.prod(axis=2).mean(axis=2),
        all_four=correct.prod(axis=3).prod(axis=2),
        correct12=correct[:, :, :, 0].mean(axis=2),
        correct21=correct[:, :, :, 1].mean(axis=2),
        wrong12=(y[:, :, :, 1, 5] == 1).mean(axis=2),
        wrong21=(y[:, :, :, 0, 5] == 2).mean(axis=2),
    )


def grade(k, arm, seed):
    root = f.path(k, arm, seed)
    obj = read(root / "done.json")
    cfg = f.cfg(k, arm, seed)
    assert cfg == obj["config"]
    tasks = f.build()
    assert hx(tasks) == read(f.HOME / "setup.json")["cases"]
    rows = []
    for start in range(0, len(tasks), 192):
        m = read(root / f"{start}.json")
        assert m["config"] == cfg
        rows.extend(m["answers"])
    assert hx(rows) == obj["digest"] and list(range(len(tasks))) == [
        x["id"] for x in rows
    ]
    metrics = measure(rows, tasks)
    data = np.asarray(metrics, float).reshape(96, 2, 2, 4, 6)
    output = features(data)
    assert np.all(data[..., 0] == (data[..., 5] == np.arange(4)))
    assert np.all(data[..., 2] <= data[..., 1]) and np.all(
        data[..., 0] == (data[..., 4] == 1)
    )
    store(
        root / "grade.json",
        dict(
            config=cfg,
            source=source(),
            job=os.environ["SLURM_JOB_ID"],
            generated=obj["job"],
            answers=obj["digest"],
            metrics=metrics,
            digest=hx(metrics),
        ),
    )
    print(k, arm, seed, {key: v.mean(axis=0).tolist() for key, v in output.items()})


def evaluate(k):
    arms = {}
    absolute = {}
    logs = {}
    for arm in f.ARMS:
        values = []
        seeds = (0,) if arm == "base" else f.prev.tb.SEEDS
        for sd in seeds:
            info = read(f.path(k, arm, sd) / "grade.json")
            assert info["config"] == f.cfg(k, arm, sd) and info["source"] == source()
            assert hx(info["metrics"]) == info["digest"]
            values.append(
                features(np.asarray(info["metrics"], float).reshape(96, 2, 2, 4, 6))
            )
            logs[f"{arm}-{sd}"] = {
                a: info[a] for a in ("job", "generated", "answers", "digest")
            }
        arms[arm] = {t: np.stack([a[t] for a in values]) for t in values[0]}
        absolute[arm] = {
            g: {
                t: dict(
                    pp=float(100 * a[:, :, i].mean()),
                    seeds=(100 * a[:, :, i].mean(1)).tolist(),
                )
                for t, a in arms[arm].items()
            }
            for i, g in enumerate(GUIDES)
        }
    gaps = {t: value - arms["live-1"][t] for t, value in arms["live-0"].items()}
    diff = {
        g: {
            t: dict(new=summary(v[1:, :, i]), pilot=summary(v[:1, :, i]))
            for t, v in gaps.items()
        }
        for i, g in enumerate(GUIDES)
    }
    prim = diff["permissive"]["mixed"]["new"]
    flag = prim["pp"] >= 5 and min(prim["per_seed"]) > 0 and prim["interval95"][0] > 0
    base = absolute["base"]["permissive"]["mixed"]["pp"]
    return dict(
        absolute=absolute,
        effects=diff,
        receipts=logs,
        directional=flag,
        specific=flag
        and base >= 60
        and diff["permissive"]["specific"]["new"]["interval95"][0] > 0,
    )


def main():
    output = {k: evaluate(k) for k in f.KEYS}
    store(
        f.HOME / "report.json",
        dict(models=output, source=source(), n=96, job=os.environ["SLURM_JOB_ID"]),
    )
    print({k: obj["effects"]["permissive"]["mixed"] for k, obj in output.items()})


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "report":
        main()
    else:
        grade(*sys.argv[1:3], int(sys.argv[3]))
