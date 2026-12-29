"""Three paired fits of the two available primary writers for a dated working draft.

All additional arms are retained in the study. This export does not mark it complete.
"""

from argparse import ArgumentParser
from collections import defaultdict
from tiebench import sha256_file, load_json, save_json
import numpy as np
from . import once_report as r


def summarize(check):
    d = r.d
    arms = ("forkF", "forkL")
    assert d.ARMS[:2] == arms and len(d.SEEDS) == 3
    repeated = defaultdict(list)
    results = {}
    for writer in d.MODELS:
        tables, flags, anchors, receipts, orig = r.collect(writer, d.SEEDS, arms)
        assert len(orig) == len(receipts) == 6
        tests = {}
        for j, key in enumerate(d.TASKS):
            panel = r.panels(tables, key, flags, 177021 + 100 * j)
            arrays = r.values(tables, key)["work"]
            modes = panel["modes"]
            n = modes["work"]["all"]["n"]
            metrics = {}
            for mode in ("work", "direct"):
                good = np.stack(
                    [tables[a][key][:, :, d.MODES.index(mode), :, 0] for a in arms]
                )
                for u, name in enumerate(("F", "L")):
                    for pos in (0, 1):
                        metrics[mode + name + str(pos + 1)] = good[u, :, :, pos]
                metrics[mode + "_difference"] = (good[0] - good[1]).mean(-1)
                if mode == "direct":
                    direct = good.prod((0, 3))
                target = (
                    good[0, :, :, 0]
                    + good[1, :, :, 1]
                    - good[0, :, :, 1]
                    - good[1, :, :, 0]
                ) / 2
                assert np.allclose(
                    100 * target.mean(1),
                    modes[mode]["all"]["values"]["F_correct"]["fits"],
                )
            metrics.update(
                all_direct=direct,
                joint=direct * arrays["F_aligned"],
                reverse=direct * arrays["F_mirror"],
            )
            tally = {}
            for name in ("all_direct", "joint", "reverse"):
                z = metrics[name]
                tally[name] = dict(
                    per=z.sum(1).astype(int).tolist(),
                    every=int(z.all(0).sum()),
                    any=int(z.any(0).sum()),
                )
            repeated[key].append((anchors[key], metrics["joint"]))
            series = r.path_report.stats(metrics, np.ones(n, bool), 8984 + j)
            tests[key] = dict(primary=panel, rates=series, tallies=tally)
        results[writer] = dict(
            tests=tests, receipts=receipts, source=orig, items=anchors
        )
    stable = {}
    for key, vals in repeated.items():
        x, y = vals
        assert x[0] == y[0]
        stable[key] = dict(
            both=int((x[1].any(0) & y[1].any(0)).sum()),
            all_six=int((x[1].all(0) & y[1].all(0)).sum()),
        )
    rec = dict(
        script=sha256_file(__file__),
        scorer=sha256_file(r.__file__),
        bootstrap=sha256_file(r.path_report.__file__),
        protocol=d.LOCK,
        seeds=list(d.SEEDS),
        arms=list(arms),
        results=results,
        stable=stable,
    )
    filename = d.OUT / "pair_3fits_interim.json"
    if not filename.exists() and not check:
        save_json(filename, rec)
    assert load_json(filename) == rec
    print(stable, sha256_file(filename))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--check", action="store_true")
    summarize(**vars(cli.parse_args()))
