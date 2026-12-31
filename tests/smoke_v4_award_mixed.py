"""Exercise mixed-bank and controlled scoring without any evaluation datasets."""

import numpy as np
from transformers import AutoTokenizer
from tiebench import model_path
from v4 import (
    award_matrix as m,
    award_tables as t,
    award_table_report as rep,
    award_mixed_report as mixed,
)
from v4.award_bank import KEYS


def checks():
    y = [1, 2, 3, 4, 5, 6]
    others = [y, [1, 3, 4, 5], [1, 2, 3, 0], [7, 2]]
    assert m.masks(y, others, 0, [0, 1, 2]) == ([1, 3], [4, 5])
    assert m.masks(y, [y, y], 0, [0, 1]) == ([], [])
    matched, err = m.match([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], [1, 3])
    assert len(set(matched)) == 2 and not set(matched) & {1, 3}
    assert all(x == 0 for x, _ in err)
    assert m.match([1, 2, 3], [1, 2]) == (None, [])
    for k in KEYS:
        tok = AutoTokenizer.from_pretrained(model_path(k), local_files_only=True)
        for d in m.DOMAINS:
            r = dict(
                id="x",
                domain=d,
                candidates=["first", "second", "answer 12", "answer 11"],
                jud_idx=2,
                pass_idxs=[0, 2, 3],
                stem="Problem",
            )
            for b in range(6):
                p, a, s, z = m.inputs(tok, k, r, b)
                assert (
                    len(p[0]) == len(p[1])
                    and len(a) > 1
                    and len(s) == 2
                    and set(s).isdisjoint(z)
                )
                assert m.permute(r, b)[1] == r["candidates"][1]
    toy = t.evaluation()[:2]
    answers = []
    for r in toy:
        for a in (
            t.code(r["cs"][0]),
            "invalid",
            *(q[j] for q in r["small"] for j in ("right", "wrong", "right")),
        ):
            answers.append(dict(id=len(answers), raw=a, ended=True))
    result = rep.grade(answers, toy)
    assert (
        result["first"].all()
        and not result["last"].any()
        and result["wrong_last_both"].all()
    )
    iv = mixed.interval(
        {"math": np.full((6, 3), 0.5), "code": np.full((6, 17), -0.25)}, 0.005
    )
    assert abs(iv["pp"] - 12.5) < 1e-8 and abs(iv["lb"] - 12.5) < 1e-8
    print(
        "passed mask, matched control, both student tokenizers, grading, paired block resampling"
    )


if __name__ == "__main__":
    checks()
