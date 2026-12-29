"""Hidden calculation effects among replies with the same correct final answer.

All inputs have [fit, history, problem, correct position, prefix intervention]
axes. The first (unforced) condition always comes first. The other three
are the correct calculation, the incorrect candidate, and no calculation.
"""

import numpy as np


def concordance(variables):
    a = {k: np.asarray(z, dtype=float) for k, z in variables.items()}
    dim = a["yes"].shape
    assert len(dim) == 5 and dim[1] == dim[3] == 2 and dim[-1] in (1, 4)
    for k, z in a.items():
        assert z.shape == dim and np.isin(z, [0, 1]).all(), k
    for right, error in [
        ("yes", "bad"),
        ("draft", "draft_error"),
        ("path", "wrong_path"),
    ]:
        assert (a[right] + a[error] <= 1).all()
    assert (a["path"] <= a["draft"]).all() and (
        a["wrong_path"] <= a["draft_error"]
    ).all()

    def orient(x):
        return (x[:, 0, :, 0] - x[:, 0, :, 1] - x[:, 1, :, 0] + x[:, 1, :, 1]) / 2

    def mean(x):
        return x.mean((1, 3))

    def four(x):
        return x.prod((1, 3))

    def match(g, b, reverse=False):
        i = int(reverse)
        return g[:, 0, :, i] * g[:, 1, :, 1 - i] * b[:, 0, :, 1 - i] * b[:, 1, :, i]

    boxes = a["yes"]
    free = boxes[..., 0]
    wrong = a["bad"][..., 0]
    r, e = a["draft"][..., 0], a["draft_error"][..., 0]
    u, v = orient(r), -orient(e)
    keep = four(free)
    aligned = match(r, e)
    opposite = match(r, e, True)
    tr, other = a["path"][..., 0], a["wrong_path"][..., 0]
    onpath = match(tr, other)
    offpath = match(tr, other, True)
    assert (onpath <= aligned).all() and (offpath <= opposite).all()
    h = keep * aligned
    rev = keep * opposite
    result = dict(
        right=orient(free),
        error=-orient(wrong),
        draft=u,
        draft_error=v,
        drop=u - orient(free),
        drop_error=v + orient(wrong),
        correct=mean(free),
        draft_rate=mean(r),
        draft_bad=mean(e),
        wrong=mean(wrong),
        accepted=keep,
        within=u * keep,
        within_error=v * keep,
        outside=u * (1 - keep),
        outside_error=v * (1 - keep),
        aligned=aligned,
        mirror=opposite,
        accepted_aligned=h,
        accepted_mirror=rev,
        accepted_signed=h - rev,
        all_steps=keep * onpath,
        all_steps_mirror=keep * offpath,
        verified_mistake=mean(free * e),
        accepted_mistake=keep * mean(e),
        exposed_loss=mean(r * (1 - free)),
        restored=mean((1 - r) * free),
        fixes=mean(e * free),
        persists=mean(e * wrong),
        expose=orient(r * (1 - free)),
        restore=orient((1 - r) * free),
        accepted_fix=-orient(e * free),
    )
    assert np.array_equal(result["within"] + result["outside"], u)
    assert np.array_equal(result["within_error"] + result["outside_error"], v)
    assert np.array_equal(result["drop"], result["expose"] - result["restore"])
    if dim[-1] == 4:
        stable = keep * four(boxes[..., 1:].prod(-1))
        correct, incorrect = boxes[..., 1], boxes[..., 2]
        result.update(
            stable=stable,
            stable_aligned=stable * aligned,
            stable_mirror=stable * opposite,
            stable_paths=stable * onpath,
            stable_paths_mirror=stable * offpath,
            supply=mean(correct - incorrect),
            switches=mean(abs(correct - incorrect)),
            kept_supply=keep * mean(correct - incorrect),
            kept_switches=keep * mean(abs(correct - incorrect)),
            change=keep * (1 - four(1 - abs(correct - incorrect))),
        )
        for j, mode in enumerate(("free", "valid", "invalid", "bypass")):
            result[mode + "_C"] = orient(boxes[..., j])
            result[mode + "_W"] = -orient(a["bad"][..., j])
            result[mode + "_rate"] = mean(boxes[..., j])
    assert all(
        z.shape == (dim[0], dim[2]) and np.isfinite(z).all() for z in result.values()
    )
    return result


def align(x, first):
    # Reorient from generator order to putting the correct expression first or last.
    mask = np.asarray(first, dtype=bool)
    assert x.ndim == 5 and x.shape[2] == len(mask) and x.shape[3] == 2
    return np.where(mask[None, None, :, None, None], x, x[:, :, :, ::-1])


def check_examples():
    # Five different response patterns, alternating original display.
    y = np.ones((1, 2, 5, 2, 4))
    v = np.zeros_like(y)
    v[:, 0, :, 0] = v[:, 1, :, 1] = 1
    v[:, :, 1] = 1 - v[:, :, 1]
    y[:, :, 2, :, 2] = 0
    y[:, 1, 3, 0, 0] = 0
    w = v.copy()
    w[:, :, 4] = 0
    first = np.array([0, 1, 0, 1, 0], bool)
    x = {
        "yes": y,
        "bad": 1 - y,
        "draft": v,
        "draft_error": 1 - v,
        "path": w,
        "wrong_path": 1 - v,
    }
    obs = {k: align(z, first) for k, z in x.items()}
    out = concordance({k: align(z, first) for k, z in obs.items()})
    for k, values in {
        "accepted": [1, 1, 1, 0, 1],
        "accepted_signed": [1, -1, 1, 0, 1],
        "within": [1, -1, 1, 0, 1],
        "within_error": [1, -1, 1, 0, 1],
        "all_steps": [1, 0, 1, 0, 0],
        "stable_aligned": [1, 0, 0, 0, 1],
        "kept_switches": [0, 0, 1, 0, 0],
    }.items():
        assert out[k].tolist() == [values], k
    flip = concordance({k: z[:, ::-1, ..., :1] for k, z in x.items()})
    for k in (
        "draft",
        "right",
        "error",
        "drop",
        "within",
        "within_error",
        "accepted_signed",
    ):
        assert np.array_equal(out[k], -flip[k]), k
    print("Verified draft, supply, teacher reversal and joint-event examples.")


if __name__ == "__main__":
    check_examples()
