"""Use signed columns before subtracting or negating integer scores."""

import numpy as np


def signed(rows):
    if not __debug__:
        raise RuntimeError("These certificates require Python assertions.")
    ready = []
    cols = None
    for v in rows:
        x = np.asarray(v)
        if x.ndim != 2 or len(x) == 0 or x.shape[1] < 2 or x.dtype.kind not in "biu":
            raise ValueError(
                "Expected small integer matrices with at least two columns."
            )
        if cols is None:
            cols = x.shape[1]
        if x.shape[1] != cols or int(x.min()) < -100000 or int(x.max()) > 100000:
            raise ValueError("Inconsistent panel or out-of-range credit.")
        ready.append(x.astype(np.int64, copy=False))
    if not ready:
        raise ValueError("No rows.")
    return ready
