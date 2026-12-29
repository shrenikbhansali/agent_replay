"""The four-call comparison at a fixed display includes two Work and two Direct draws."""

import numpy as np

if __package__:
    from . import joint_sample as bounds
else:
    import joint_sample as bounds


def measure(x, arms, unit=bounds.UNIT):
    p, q, r, s = bounds.paths(x, arms)
    # axis order is F correct-first, F correct-last, L correct-first, L correct-last
    grouped = []
    for slots in ((0, 2), (1, 3)):
        a, b, c, d = [v[..., slots] for v in (p, q, r, s)]
        grouped.append(bounds.ranges(a, b, c, d, unit))
    return {k: (grouped[0][k] + grouped[1][k]) / 2 for k in grouped[0]}


def example():
    t = np.array([1.0, 0.0]).reshape(1, 1, 1, 2)
    both = np.ones_like(t)
    a = np.concatenate((t, both), axis=2)
    b = np.concatenate((1 - t, both), axis=2)
    p = dict(F=dict(mass=a, bad_mass=1 - a), L=dict(mass=b, bad_mass=1 - b))
    assert measure(p, ("F", "L"), 0)["lower"].item() == 1
    assert measure(p, ("L", "F"), 0)["upper"].item() == -1
    a[:, :, 0, 1], b[:, :, 0, 1] = 1.0, 0.0
    p = dict(F=dict(mass=a, bad_mass=1 - a), L=dict(mass=b, bad_mass=1 - b))
    # Fixed F right and L wrong in both displays now gives one success and one mirror.
    assert measure(p, ("F", "L"), 0)["lower"].item() == 0
    assert measure(p, ("F", "L"), 0)["event"].item() == 0.5
    print("Verified fixed-display histories and reversed display signs.")
