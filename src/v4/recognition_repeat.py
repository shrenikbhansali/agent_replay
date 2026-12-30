"""Post hoc development sensitivity to sampling more proposals on each existing stem."""

from pathlib import Path
import json
import numpy as np
from tiebench import sha256_file
from . import recognition_summary as d
from . import recognition_score as s
from .recognition_proposals import HOME, put

METRICS = [
    "parseable",
    "finished",
    "shorter",
    "qwen3",
    "o37",
    "qwen3_error",
    "o37_error",
]


def compare(scores, correct, usable):
    # U statistic for each question. Never count pairs as independent.
    out = np.full((len(scores), scores.shape[-1]), np.nan)
    for i, (x, y, z) in enumerate(zip(scores, correct, usable, strict=True)):
        a = x[y & z]
        b = x[(~y) & z]
        if not len(a) or not len(b):
            continue
        delta = a[:, None] - b[None, :]
        out[i] = ((delta > 0) + 0.5 * (delta == 0)).mean((0, 1))
    return out


def summarize(x, w):
    ok = np.isfinite(x[:, :, 0])
    assert np.all(np.isfinite(x) == ok[:, :, None])

    def mean(g):
        den = w @ ok[:, g].astype(float)
        return np.divide(
            w @ np.nan_to_num(x[:, g, :]),
            den[:, None],
            out=np.full((len(w), len(METRICS)), np.nan),
            where=den[:, None] > 0,
        )

    a, b = mean(0), mean(1)
    v = (a + b) / 2

    def stat(arr):
        return dict(
            estimate=arr[0],
            ci90=np.nanquantile(arr[1:], [0.05, 0.95]).tolist(),
            omitted=int(np.isnan(arr[1:]).sum()),
        )

    assert np.isfinite(v[0]).all()
    return dict(
        stems=ok.sum(0).tolist(),
        union=int(ok.any(1).sum()),
        overlap=int(ok.all(1).sum()),
        by_generator={name: dict(zip(METRICS, m[0])) for name, m in zip(d.GEN, [a, b])},
        average={name: stat(v[:, j]) for j, name in enumerate(METRICS)},
        reader_less_control={
            r + "-" + m: stat(v[:, j] - v[:, i])
            for j, r in enumerate(METRICS[3:5], 3)
            for i, m in enumerate(METRICS[:3])
        },
    )


def main():
    qs = [r["id"] for r in s.questions("eval") if r["panel"] == "evaluation"]
    assert len(qs) == 480
    gold = np.zeros((480, 2, 4), bool)
    data = np.zeros((480, 2, 4, len(METRICS)))
    digests = {}
    for bank in (1, 2):
        labels, _, form = d.grades(bank, "eval")
        # Include only validated D0 summaries.
        raw = []
        for key in s.READERS:
            f = HOME / f"bank{bank}" / f"{key}.json"
            digests[f"{bank}/{key}"] = sha256_file(f)
            raw.append(s.read(bank, key))
        for i, u in enumerate(qs):
            for k, g in enumerate(d.GEN):
                for j in (0, 1):
                    ix = (u, g, j)
                    a = 2 * (bank - 1) + j
                    gold[i, k, a] = labels[ix]
                    parsed, ended, n = form[ix]
                    data[i, k, a] = [parsed, ended, -n] + [
                        (r[ix][v] - r[ix][v + 1]) / 2 for v in (0, 2) for r in raw
                    ]
    usable = data[:, :, :, 0].astype(bool) & data[:, :, :, 1].astype(bool)
    w = np.vstack(
        [
            np.ones(480),
            np.random.default_rng(d.SEED).multinomial(
                480, np.ones(480) / 480, size=d.DRAWS
            ),
        ]
    )
    out = {}
    for name, keep in [
        ("bank1", [1, 1, 0, 0]),
        ("bank2", [0, 0, 1, 1]),
        ("four", [1, 1, 1, 1]),
    ]:
        for mode, mask in [("all", np.ones_like(gold)), ("finished_parsed", usable)]:
            y = mask & np.array(keep, dtype=bool)
            x = np.stack(
                [compare(data[:, k], gold[:, k], y[:, k]) for k in range(2)], axis=1
            )
            info = summarize(x, w)
            if mode == "all" and name != "four":
                for r in s.READERS:
                    prev = json.loads((HOME / name / f"{r}.json").read_bytes())
                    assert abs(prev["primary"] - info["average"][r]["estimate"]) < 1e-9
            out[name + "_" + mode] = info
            print(
                name,
                mode,
                info["stems"],
                info["union"],
                [round(v["estimate"], 4) for v in info["average"].values()],
            )
    put(
        HOME / "repeat.json",
        dict(analysis=sha256_file(Path(__file__)), parents=digests, scenarios=out),
    )


if __name__ == "__main__":
    main()
