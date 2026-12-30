"""Exploratory tie diagnosis on the original D0 crossed display subset."""

from pathlib import Path
from collections import defaultdict
import json
import re
import numpy as np
from tiebench import sha256_file
from . import recognition_score as s
from . import recognition_summary as d
from .recognition_proposals import HOME, put


def decisions(margins, coin):
    # return 1 for choosing the physically first item. Ties use a common identity.
    return [
        int((coin ^ (i % 2)) == 0) if val == 0 else int((val > 0) != (i >= 2))
        for i, val in sorted(margins.items())
    ]


def summarize(xs):
    m = np.array([r[:2] for r in xs])
    out = dict(
        n=len(xs),
        original_first=int(m[:, 0].sum()),
        reversed_first=int(m[:, 1].sum()),
        first_in_both=int(m.prod(1).sum()),
        same_solution=int((m.sum(1) == 1).sum()),
    )
    cross = np.array([r for r in xs if len(r) == 4])
    if len(cross):
        a = cross[:, :2].mean(1)
        b = cross[:, 2:].mean(1)
        out["crossed"] = dict(
            n=len(a),
            ordinary_first=a.mean(),
            renumbered_first=b.mean(),
            first_across_mappings=(a + b).mean() / 2,
            one_across_mappings=(a + 1 - b).mean() / 2,
            always_first=int(cross.prod(1).sum()),
            always_one=int(((a == 1) & (b == 0)).sum()),
        )
    return out


def main():
    exposure = json.loads((HOME / "exposure.json").read_bytes())
    result = {}
    for b in (1, 2):
        grades, _, form = d.grades(b, "train")
        props = [s.verified(b, "train", key) for key in d.GEN]
        rows = s.questions("train")
        result[b] = {}
        for k, key in enumerate(s.TEACHERS):
            data = s.read(b, key)
            labels = defaultdict(list)
            for row in rows:
                u = row["id"]
                xs = [p[u, 0]["text"] for p in props]
                modes = data[u,]
                assert set(modes) == set(range(len(modes)))
                slot = decisions(
                    modes, s.coin(b, u, "tie") ^ s.coin(b, u, "acquisition")
                )
                count = sum(grades[u, g, 0] for g in d.GEN)
                name = ["neither", "one", "both"][count]
                labels[name].append(slot)
                if count == 2:
                    different = len({re.sub(r"\s+", "", x).casefold() for x in xs}) == 2
                    finished = all(all(form[u, g, 0][:2]) for g in d.GEN)
                    if different:
                        labels["both_distinct"].append(slot)
                        if finished:
                            labels["both_distinct_finished"].append(slot)
                            if all(x.count("\\boxed{") == 1 for x in xs):
                                labels["also_one_box"].append(slot)
            info = {a: summarize(x) for a, x in labels.items()}
            ties = exposure["primary"]["original_tie_assignments"][b - 1][k]
            assert info["both"]["original_first"] == ties[0] and info["both"][
                "n"
            ] == sum(ties)
            assert (
                sum(info[g]["crossed"]["n"] for g in ("one", "both", "neither")) == 256
            )
            result[b][key] = info
            print(b, key, info["both_distinct_finished"])
    put(
        HOME / "ties.json",
        dict(
            source=sha256_file(Path(__file__)),
            exposure=sha256_file(HOME / "exposure.json"),
            banks=result,
        ),
    )


if __name__ == "__main__":
    main()
