"""Verify integer remapping and statistics before new labels are scored."""

import os
import numpy as np
from v4 import replay_labels as l, functional_report as f
from v4.award_data import store
from tiebench import sha256_file


def trial(picks):
    return l.measure(np.eye(4)[np.array(picks)], [True] * 4, list("abcd"))


def check():
    position = trial([[0, 0], [3, 3]])
    number = trial([[0, 0], [0, 0]])
    content = trial([[0, 3], [3, 0]])
    assert position["symmetric"] == 1 and position["antisymmetric"] == 0
    assert number["symmetric"] == 0 and number["antisymmetric"] == 1
    assert number["move_number"] == 1 and number["move_order_fixed_labels"] == 0
    assert position["move_number"] == 0 and position["move_order_fixed_labels"] == 1
    assert all(
        content[k] == 0 for k in ("S", "R", "move_number", "move_order_fixed_labels")
    )
    result = l.summarize([("a", position), ("b", number)])
    assert (
        result["metrics"]["symmetric"]["mean"] == 0.5
        and result["metrics"]["R"]["mean"] == 0
    )
    x = np.zeros((96, 2, 2, 4, 6))
    x[..., 0] = 1
    x[..., 5] = np.arange(4)
    assert all(z.shape == (96, 2) for z in f.features(x).values())
    assert f.features(x)["all_four"].mean() == 1
    x[:, :, :, 1:3, 0] = 0
    assert f.features(x)["specific"].mean() == -1
    assert f.features(x)["both_orders"].mean() == 0
    for j in range(4):
        prompts, sig = l.shard("math", j)
        assert len(prompts) in (648, 656) and len(sig) == 64
    store(
        l.HOME / "fixture.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            passed=True,
            source=sha256_file(l.__file__),
            analysis=sha256_file(f.__file__),
        ),
    )


if __name__ == "__main__":
    check()
