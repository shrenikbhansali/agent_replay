"""Post hoc completion check for base-model competence with identical prompts."""

import argparse
import os
from tiebench import hx, save_json, sha256_file, load_json
from . import signed_tables as t, crossover, math_generate, signed_report as s

PLAN = t.a.ROOT / "prereg/v4_table_completion.md"


def grade(row, gold):
    a, _ = t.d.path_check.parse(row)
    nums = t.d.path_check.NUM.findall(row["raw"].replace(",", ""))
    return dict(
        ended=row["ended"],
        valid=len(a) == 1,
        strict=len(a) == 1 and a[0] == gold,
        last=bool(row["ended"] and nums and t.d.path_check.numeric(nums[-1]) == gold),
    )


def run(r):
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    bank, meta = t.bank(r)
    cases, manifest = t.cohort()
    assert all(meta[k] == v for k, v in manifest.items())
    job = os.environ["SLURM_JOB_ID"]
    folder = t.HOME / f"extended-{r}"
    panel = {v["uid"]: v for v in cases if v["z"] != v["y"]}
    ev = [
        (u, x)
        for u, x in bank
        if u.split("-")[0] in panel and u.endswith(("-no", "-rule"))
    ]
    assert len(ev) == 2 * len(panel) == 1038
    net, tok = math_generate.load_model(r)
    opts = dict(limit=2048, cap=1024, budget=10000, batch=32, probe=False)
    rows = crossover.infer(net, tok, [u for u, x in ev], [x for u, x in ev], opts)
    path = folder / (job + ".gz")
    t.d.td.cache.write(path, rows)
    receipt = dict(
        n=len(ev),
        outputs=sha256_file(path),
        bank=hx(meta),
        job=job,
        inputs=hx(ev),
        reader=r,
        protocol=sha256_file(PLAN),
        program=sha256_file(__file__),
        original=sha256_file(t.PUBLIC.parent / "table_baselines.json"),
    )
    raw = s.read_values(path, receipt, ev, cap=1024)
    assert load_json(t.PUBLIC)["cohort"] == hx(cases)
    for key in ("no", "rule"):
        by_format = {
            fmt: s.stats.table(
                raw,
                [v for v in panel.values() if v["kind"] == fmt],
                lambda out, v: grade(out[v["uid"] + "-" + key], v["y"]),
            )
            for fmt in ("frequency", "stem")
        }
        receipt[key] = s.means(by_format, False)
        print(key, receipt[key]["macro"])
    save_json(t.PUBLIC.parent / ("extended-" + r + ".json"), receipt)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("r", choices=t.d.READERS)
    run(cli.parse_args().r)
