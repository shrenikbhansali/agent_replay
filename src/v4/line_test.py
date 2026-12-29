"""Artificial data with pure annotation, presentation, and intervention effects."""

import numpy as np
from . import line_data as d, line_metrics as metrics


def verify():
    assert d.first("23*7\n\nProblem\n203", False) == ("23*7", True)
    assert d.first("7 + 3", False) == ("7 + 3", False)
    assert d.first("", True) == ("", True)
    # One problem type gains a solver success. In the other, roles reverse.
    n = 12
    z = np.zeros((3, 3, n, 2, 2, 2, 4), float)
    flags = np.ones((n, 2, 11), bool)
    flags[:, :, 0] = 0
    flags[:, :, 2] = 0
    flags[:, :, 6] = 0
    flags[:, :, 8] = 0
    flags[:, :, 10] = 0
    flags[:4, :, 9] = 0
    z[..., 2:] = 1
    # A tail suppresses all last-placed use of the new proposal in Equal.
    z[:, 2, :, 1, 1, :, 0] = 1
    z[:, 2, :, 0, 1, 0, 0] = 1
    z[:, 2, :4, 0, 1, 1, 0] = 1
    # The new solver is always correct and the companion wrong.
    for pos in (0, 1):
        z[:, pos, :, :, 1, pos, 0] = 1
        z[:, pos, :, :, 1, 1 - pos, 1] = 1
    flags[0, 1, 6] = True
    flags[0, 1, 0] = True
    z[:, :, :, :, 0, :] = z[:, :, :, :, 1, :] * 0
    z[:, :, :, :, 0, :, 2:] = 1
    g = metrics.values(z, flags, z[:, :, :, 0, :, :, 0])
    assert (g["isolated"]["equal_diff"] == 1).all()
    assert (g["remainder"]["equal_diff"] == 0).all()
    assert g["isolated"]["equal_lost_1"].sum() == 0
    assert np.allclose(g["all"]["equal_diff"].mean(), 2 / 3)
    assert (g["new"]["aligned"] == 1).all() and (g["new"]["mirror"] == 0).all()
    assert (g["new"]["C"] == 1).all() and (g["new"]["W"] == 1).all()
    assert (g["replacement"]["line_R"] == 1).all()
    assert g["replacement"]["line_R01"].sum() == 3 * (n - 1)
    assert (g["replacement"]["diff_R"] == 0).all()
    # Reversing histories reverses the interaction but not the tail contrast in Equal.
    rev = z[:, [1, 0, 2]]
    g = metrics.values(rev, flags, rev[:, :, :, 0, :, :, 0])
    assert (g["new"]["mirror"] == 1).all()
    assert (g["replacement"]["line_R"] == -1).all()
    assert (g["isolated"]["equal_diff"] == 1).all()
    print("Verified stopped text, condition maps, replacement signs and denominators.")


if __name__ == "__main__":
    verify()
