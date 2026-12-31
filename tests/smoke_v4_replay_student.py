"""Check the actual student shuffler, paired effects, held-out prompts and early readouts."""

import os
import random
import numpy as np
from transformers import AutoTokenizer
from tiebench import hx, model_path, sha256_file
from v4 import replay_student as s, replay_result as res, recombine_report as cr
from v4.award_data import store


def check():
    for a in range(11):
        for b in range(11):
            for sd in s.p.SEEDS:
                lengths = [1] * a + [2] * b
                random.Random(sd).shuffle(lengths)
                indices, t = s.order_indices(lengths, sd)
                random.Random(sd).shuffle(indices)
                assert indices == t
                n = 0
                for size in lengths:
                    assert indices.index(n) // 4 == indices.index(n + size - 1) // 4
                    n += size
    x = np.zeros((3, 4, 4))
    y = x.copy()
    y[:, :, 1] = 1.0
    both = res.compare(dict(aligned=y, crossed=x), np.ones(4, bool), -1)
    assert (
        both["raw"]["pp"] == 100
        and both["predicted"]["pp"] == -100
        and not both["success"]
    )
    optimal = np.tile(cr.r.ASSIGN, (2, 3, 3, 1))
    assert cr.metrics(optimal)["6"]["both_mixed"].mean() == 1
    assert cr.metrics(optimal)["5"]["instruction12"].mean() == 1
    assert cr.metrics(np.full_like(optimal, "11"))["6"]["both_mixed"].mean() == 0


def test_panel():
    test = {}
    for d in s.p.DOMAINS:
        panel = s.p.verify(d)
        for k in s.KEYS:
            tok = AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
            ids = s.render(tok, k, panel)
            train = []
            for r, a, b in zip(panel[:6], (0, 1, 2, 3, 0, 2), (1, 1, 0, 2, 2, 2)):
                train.append(
                    dict(
                        r,
                        candidates=["python", "solution", "sample", "final"],
                        picks=[a, b],
                        pass_idxs=[1, 2, 3],
                    )
                )
            grouped = s.make_train(tok, k, train)
            assert [len(v) for v in grouped] == [1, 2, 1, 2, 1, 2]
            for seed in s.p.SEEDS:
                s.compile_order(grouped, seed)
            test[d + "-" + k] = dict(digest=hx(ids), length=max(map(len, ids)))
    return test


if __name__ == "__main__":
    os.umask(0o077)
    check()
    prompts = test_panel()
    print(prompts)
    partial = {}
    rows = cr.r.tasks("pilot")
    for arm in ("base", "live-0", "live-1"):
        x, rec = cr.check("pilot", "qwen3", arm, 0 if arm == "base" else 259201, rows)
        partial[arm] = dict(
            receipt=rec,
            valid=int((x != "invalid").sum()),
            pp={
                j: {k: float(v.mean() * 100) for k, v in a.items()}
                for j, a in cr.metrics(x[None]).items()
            },
        )
    print(partial)
    store(
        s.HOME / "fixture.json",
        dict(
            prompts=prompts,
            passed=True,
            source=sha256_file(s.__file__),
            grader=sha256_file(res.__file__),
            protocol=s.p.source(),
            job=os.environ["SLURM_JOB_ID"],
            early_splice=partial,
        ),
    )
