"""Paired development estimates for the fixed-prefix test."""

import json
from pathlib import Path
import os
import numpy as np
from tiebench import hx, sha256_file
from . import late_local as local
from .recognition_public_panel import save

SEED = 257101


def metrics(x):
    # problem x competitor type x order x position x readout
    raw = x.reshape(len(x), 2, 2, 2, 2)
    out = {}
    for k, name in enumerate(("loss", "logodds")):
        z = raw[..., k]
        diff = z[:, :, 1] - z[:, :, 0]
        size = abs(diff)
        for j, at in enumerate(["previous", "current"]):
            for i, kind in enumerate(["open", "resolved"]):
                for field, value in [
                    ("abs", size[:, i, j]),
                    ("signed", diff[:, i, j]),
                    ("level", z[:, i, :, j].mean(1)),
                ]:
                    out[f"{name}_{at}_{kind}_{field}"] = value
            out[f"{name}_{at}"] = size[:, 0, j] - size[:, 1, j]
        out[name + "_interaction"] = out[name + "_current"] - out[name + "_previous"]
    return out


def summary(values, mask):
    idx = np.flatnonzero(mask)
    n = len(idx)
    result = dict(n=n)
    if n == 0:
        return result
    x = np.stack([v[idx] for v in values.values()], axis=1)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.ones(n) / n, 10000)
    boots = (weights @ x) / n
    for i, k in enumerate(values):
        v = x[:, i]
        result[k] = dict(
            mean=float(v.mean()),
            median=float(np.median(v)),
            interval95=np.quantile(boots[:, i], [0.025, 0.975]).tolist(),
            trimmed10=float(np.sort(v)[n // 10 : n - n // 10].mean()),
            positive=int((v > 0).sum()),
            zero=int((v == 0).sum()),
        )
    return result


def read(k, rows):
    records = {}
    sources = []
    for p in range(local.PARTS):
        path = local.HOME / k / f"{p}.json"
        d = json.loads(path.read_bytes())
        part = rows[p :: local.PARTS]
        assert d["cfg"] == local.config(k, p, part)
        assert d["digest"] == hx(d["records"])
        for a, r in zip(d["records"], part, strict=True):
            assert r["id"] == a["id"] and r["id"] not in records and r["j"][k] == a["t"]
            assert (
                a["ratio"] <= 1.25
                and a["width"][0] == a["width"][1]
                and a["width"][2] == a["width"][3]
            )
            records[a["id"]] = a
        sources.append(dict(job=d["job"], gpu=d["gpu"], digest=sha256_file(path)))
    data = [records[r["id"]] for r in rows]
    x = np.array([a["scores"] for a in data])
    assert x.shape == (len(rows), 4, 2, 2) and np.isfinite(x).all()
    assert np.allclose(x[..., 0], np.logaddexp(0.0, -x[..., 1]), atol=0.0001)
    z = metrics(x)
    near_loss = (
        abs(z["loss_current_open_level"] - z["loss_current_resolved_level"]) <= 0.5
    )
    near_len = np.array([v["ratio"] <= 1.1 for v in data])
    all_rows = summary(z, np.ones(len(x), bool))
    main = all_rows["loss_interaction"]
    return dict(
        sources=sources,
        all=all_rows,
        depth_quantiles=np.quantile(
            [v["t"] for v in data], [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
        near_loss=summary(z, near_loss),
        near_length=summary(z, near_len),
        passes=main["mean"] >= 0.05 and main["interval95"][0] > 0,
    )


def main():
    os.umask(0o077)
    rows = local.panel()
    assert 128 <= len(rows) <= 256 and all(r["matched"] for r in rows)
    m = {k: read(k, rows) for k in local.bank.KEYS}
    out = dict(
        models=m,
        screen=all(v["passes"] for v in m.values()),
        groups=hx([r["id"] for r in rows]),
        plan=sha256_file(local.PLAN),
        report=sha256_file(Path(__file__)),
        worker=sha256_file(local.__file__),
        seed=SEED,
    )
    print({k: v["all"]["loss_interaction"] for k, v in m.items()})
    save(local.bank.pool.OUT / "local.json", out)


if __name__ == "__main__":
    main()
