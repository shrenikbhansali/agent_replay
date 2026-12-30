"""Cross-bank D0 exposure on accepted single-success questions. No writer fits."""

from itertools import combinations
import json
from pathlib import Path
import numpy as np
from tiebench import sha256_file
from . import recognition_score as s
from . import recognition_summary as d
from .recognition_proposals import HOME, put

NAMES = list(s.TEACHERS)
LABELS = [tuple(ix) for n in (1, 2, 3) for ix in combinations(range(3), n)]


def collect():
    qs = s.questions("train")
    n = len(qs)
    strata = sorted({(r["subject"], k) for r in qs for k in d.GEN})
    cells = np.zeros((n, 2, 3, len(strata), 2))
    complete = np.zeros((n, 2, 1, 1, 1))
    shadow = np.zeros((n, 2, 3))
    ties = np.zeros((n, 2, 3, 2))
    sources = {}
    for b, bank in enumerate((1, 2)):
        passed, _, form = d.grades(bank, "train")
        for t, key in enumerate(NAMES):
            scores = s.read(bank, key)
            for i, r in enumerate(qs):
                u = r["id"]
                first = s.coin(bank, u, "acquisition")
                g = [d.GEN[first], d.GEN[first ^ 1]]
                ok = [passed[u, k, 0] for k in g]
                complete[i, b] = int(all(all(form[u, k, 0][:2]) for k in g))
                choices = []
                for flip in (0, 1):
                    raw = scores[u,][flip]
                    chosen = (
                        (s.coin(bank, u, "tie") ^ first)
                        if not raw
                        else int(raw < 0) ^ flip
                    )
                    choices.append(chosen)
                identity = choices[0]
                if all(ok):
                    ties[i, b, t, identity] = 1
                if sum(ok) == 1:
                    j = ok.index(True)
                    if identity == j:
                        cells[i, b, t, strata.index((r["subject"], g[j])), j] = 1
                    shadow[i, b, t] = 0.5 * (
                        int(choices[j] == j) - int(choices[j ^ 1] == j)
                    )
            file = HOME / f"bank{bank}" / f"{key}.json"
            prev = json.loads(file.read_bytes())
            assert prev["first"] == int(cells[:, b, t, :, 0].sum())
            assert prev["accepted_singles"] == int(cells[:, b, t].sum())
            assert prev["counts"]["both_pass"] == int(ties[:, b, t].sum())
            assert abs(prev["half_shadow"] - shadow[:, b, t].mean()) < 1e-9
            sources[file.parent.name + "/" + file.name] = sha256_file(file)
    return cells, complete, shadow, ties, sources


def product(hist, ix):
    sel = hist[:, :, list(ix)]
    counts = sel.sum(-1)
    valid = np.all(counts > 0, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        signed = np.divide(
            sel[..., 0] - sel[..., 1],
            counts,
            out=np.zeros_like(counts),
            where=counts > 0,
        )
        masses = counts / counts.sum(-1, keepdims=True)
        weights = np.where(valid, masses.mean(2).min(1), 0)
        mass = weights.sum(1)
        value = np.sum(signed.mean(2).prod(1) * weights, axis=1) / mass
    return value, mass


def interval(x):
    vals = x[1:][np.isfinite(x[1:])]
    return dict(
        estimate=float(x[0]) if np.isfinite(x[0]) else None,
        interval90=d.ci(vals) if len(vals) else None,
        empty=int(len(x) - 1 - len(vals)),
    )


def analyze(cells, shadow, ties, weights):
    n = len(cells)

    def total(x):
        return (weights @ x.reshape(n, -1)).reshape(len(weights), *x.shape[1:])

    hist = total(cells)
    effects = total(shadow) / n
    panel = {}
    individual = []
    for ix in LABELS:
        name = "+".join(NAMES[j] for j in ix)
        value, mass = product(hist, ix)
        if len(ix) == 1:
            individual.append(value)
        panel[name] = dict(
            **interval(value),
            common_mass=float(mass[0]),
            shadow_by_bank=[
                interval(effects[:, b, list(ix)].mean(1)) for b in range(2)
            ],
        )
    separate = np.stack(individual)
    full = panel["+".join(NAMES)]
    loo = np.array([separate[list(ix), 0].mean() for ix in LABELS if len(ix) == 2])
    average = interval(separate.mean(0))
    return dict(
        panels=panel,
        teacher_mean=average,
        teacher_mean_leave_one_out=[float(x) if np.isfinite(x) else None for x in loo],
        original_accepted=hist[0].sum(2).astype(int).tolist(),
        original_tie_assignments=ties.sum(0).astype(int).tolist(),
        passes_exposure=bool(
            (separate[:, 0] > 0).sum() >= 2
            and (loo > 0).all()
            and all(
                panel[k]["estimate"] is not None and panel[k]["estimate"] > 0
                for k in panel
                if k.count("+") == 1
            )
            and all(
                r["estimate"] is not None
                and r["estimate"] > 0
                and r["interval90"]
                and r["interval90"][0] > 0
                and not r["empty"]
                for r in (full, average)
            )
        ),
    )


def main():
    cells, complete, shadow, ties, files = collect()
    n = len(cells)
    w = np.random.default_rng(d.SEED).multinomial(n, np.ones(n) / n, size=d.DRAWS)
    weights = np.vstack([np.ones((1, n)), w])
    out = dict(
        script=sha256_file(Path(__file__)),
        teacher_order=NAMES,
        files=files,
        n=n,
        primary=analyze(cells, shadow, ties, weights),
        finished_parsed=analyze(
            cells * complete,
            shadow * complete[:, :, :, 0, 0],
            ties * complete[:, :, :, :, 0],
            weights,
        ),
    )
    put(HOME / "exposure.json", out)
    for k in ("primary", "finished_parsed"):
        print(k, out[k]["passes_exposure"], out[k]["panels"]["+".join(NAMES)])


if __name__ == "__main__":
    main()
