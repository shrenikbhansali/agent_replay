"""Verify that constant position, copying the demonstrated position and a reversal are distinguished."""

import numpy as np
from . import worked as w, worked_report as rep, worked_check as au, worked_run as run


def simulate():
    out = {}
    for policy in w.ARMS:
        cases = []
        for k in au.KEYS:
            m, z = k.split(":")
            i, j, h = map(int, z)
            answer = (
                i ^ j ^ int(policy == "Opposite")
                if policy in w.ARMS[:2] and m in au.FULL
                else 0
            )
            ok = answer == h
            cases.append(
                (ok, not ok, ok, not ok, 1, 1, ok * 0.95, (1 - ok) * 0.95, 0, ok)
            )
        out[policy] = np.tile(
            np.asarray(cases, float).reshape(1, 1, 22, 10), (3, 9, 1, 1)
        )
    a = rep.effects(out, w.FULL)
    for k in (
        "C_good",
        "C_bad",
        "C_aligned_swap",
        "C_aligned_solution",
        "C_aligned_eight",
        "C_aligned_sixteen",
        "C_aligned_paths_swap",
        "specific",
        "Same_D",
        "Sym_position",
    ):
        assert (a[k] == 1).all(), k
    for k in (
        "C_mirror_swap",
        "C_mirror_sixteen",
        "Next_good",
        "Same_common_swap",
        "Same_position",
        "Opposite_position",
        "Sym_D",
    ):
        assert (a[k] == 0).all(), k
    assert np.allclose(a["C_lower"], 0.9) and np.allclose(a["C_upper"], 1)
    b = rep.effects({**out, "Same": out["Sym"], "Opposite": out["Sym"]}, w.FULL)
    assert not b["C_good"].any() and not b["C_aligned_swap"].any()
    c = rep.effects({**out, "Same": out["Opposite"], "Opposite": out["Same"]}, w.TRACE)
    assert (c["C_mirror_sixteen"] == 1).all() and (c["C_good"] == -1).all()
    y = np.tile([0, 1, 1, 0, 0, 0, 0, 0, 1], (3, 1))
    s = rep.stats({"contrast": y}, np.array([0, 1, 1, 2, 2, 2, 2, 2, 3]), 177151)
    assert abs(s["values"]["contrast"]["mean"] - 100 / 3) < 1e-6
    print(
        "verified fixed position, both interactions, all swaps, bounds and cluster size"
    )


def grade():
    toks = w.p.tokenizers(w.READERS)
    pairs, info = w.test_pairs(toks)
    for m in w.READERS:
        cfg = run.station(m, "Same", w.SEEDS[0])[1]
        _, proof = run.training(cfg, toks[m])
        print(m, proof["n"], proof["longest"])
        rows, bank = w.read(m, "test")
        assert info == bank["counts"]
        gp = iter(rows)
        for a, b in pairs:
            rt = w.target(b)
            logs = {}
            records = []
            for key in au.KEYS:
                tok = next(gp)
                k = tok[0]
                assert k == b[1] + ":" + key
                logs[k] = [-1.0 if t else None for t in tok[2]]
                pos = int(k[-1])
                z = dict(id=k, raw=rt[pos], ended=True, n_in=len(tok[1]), n_out=1)
                records.append((tok, z))
            result = au.panel(a, b, iter(records), logs)[-1]
            assert [int(x[1]) for x in result] == [int(t[-1]) for t in au.KEYS]
        assert next(gp, None) is None
        print("verified masks, crossed positions and per-answer IDs", m, len(rows))


if __name__ == "__main__":
    simulate()
    grade()
