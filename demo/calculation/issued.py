"""Ordinary numerical teaching. Input, acceptance and order statistics without IDs or text."""

from pathlib import Path
import json
import numpy as np

GROUPS = ("none", "single", "identical", "distinct")


def count(z):
    assert z.dtype == np.int8 and z.shape == (5425, 6)
    category, original, fresh, passed, which, used = z.T
    assert np.array_equal(np.bincount(category), [1082, 1385, 2205, 753])
    assert (
        np.isin(z[:, [1, 2, 3, 5]], (0, 1)).all() and np.isin(which, (-1, 0, 1)).all()
    )
    assert np.all((which >= 0) == ((category == 1) | ((category == 3) & (passed > 0))))
    assert (passed[category == 0] == 0).all() and (used <= passed).all()
    assert used.sum() % 16 == 0 and 0 <= (passed - used).sum() < 16
    reports = {}
    for label, mask in (("all", np.ones(z.shape[0], bool)), ("used", used == 1)):
        reports[label] = {}
        for j, kind in enumerate(GROUPS):
            cond = (category == j) & mask
            keep = cond & (passed > 0)
            record = dict(
                n=int(cond.sum()),
                passing=int(keep.sum()),
                reordered=int((keep & (original != fresh)).sum()),
            )
            obs = cond & (which >= 0)
            for key, where in (("teacher", original), ("independent", fresh)):
                first = obs & (where == which)
                record[key] = dict(
                    known=int(obs.sum()),
                    first=int(first.sum()),
                    first_kept=int((first & keep).sum()),
                )
            reports[label][kind] = record
    return dict(
        retained=int(passed.sum()),
        n=int(used.sum()),
        eligible=bool(used.sum() >= 128),
        **reports,
    )


def audit(path=Path(__file__).with_name("issued.npz")):
    seen = {}
    result = {}
    with np.load(path, allow_pickle=False) as packet:
        for k in sorted(packet):
            z = packet[k]
            seed = int(k.split("_")[-1])
            assert seed in (191001, 191002, 191003)
            assert np.array_equal(seen.setdefault(seed, z[:, :3]), z[:, :3])
            result[k] = count(z)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
