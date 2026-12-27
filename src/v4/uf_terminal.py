"""Cross terminal-marker asymmetry with all other tie decisions, on the frozen natural bank."""

import numpy as np
from tiebench import load_json, sha256_file, hx
from . import ROOT
from . import uf_design as d

PLAN = "65f150be0e0c530ab0c06000d94d827cf1aa75be766ba64db644574db98e0855"
RULE = 21
EOS = {"qwen3": 151645, "o37": 100257}


def split(data, flags, eos):
    ids = data["natural"]
    ends = data["tokens"][data["offset"][ids + 1] - 1]
    terminal = ends == eos
    flag = flags & (terminal[:, 0] != terminal[:, 1])
    audit = {}
    for i in (0, 1):
        for j in (0, 1):
            z = flags & (terminal[:, 0] == i) & (terminal[:, 1] == j)
            audit[str(i) + str(j)] = dict(
                count=int(z.sum()), clipped=int(data["clip"][ids[z]].any(1).sum())
            )
    return flag, dict(
        eos=eos,
        cells=audit,
        n_E=int(flag.sum()),
        n_C=int((flags & ~flag).sum()),
        delta=int(terminal[flags, 0].sum() - terminal[flags, 1].sum()),
        signature=hx(np.flatnonzero(flag).tolist()),
    )


def apply(base, opposite, flags, focus, orient):
    assert orient in (-1, 1)
    assert flags.dtype == focus.dtype == bool and (flags | ~focus).all()
    assert np.array_equal(base, np.ones(len(flags)))
    assert np.array_equal(opposite, 1 - 2 * flags)
    return np.where(focus == (orient == 1), base, opposite)


def prepare(data, reader, orient, seed):
    from . import uf_dpo as f

    assert sha256_file(ROOT / "prereg/v4_terminal.md") == PLAN and reader in d.MODELS
    flags = np.array([z["tie"] for z in d.read("natural")])
    focused, report = split(data, flags, EOS[reader])
    assert focused.any() and (flags & ~focused).any()
    phases, pos, receipt = f.prepare(data, "natural", 0, 1, seed)
    rev, neg, mirror = f.prepare(data, "natural", 0, -1, seed)
    assert phases == rev and receipt["strict"] == mirror["strict"]
    y = apply(pos, neg, flags, focused, orient)
    ids = [i for step in phases for group in step for i in group if flags[i]]
    assert receipt["ties"] == hx(ids)
    receipt["labels"] = hx([[i, int(y[i])] for i in ids])
    assert y.dtype == np.float32
    print("marker", reader, seed, report, "orientation", orient, flush=True)
    return phases, y, receipt


def generative(reader, arm, seed):
    from . import uf_dpo as f

    assert arm in ("endp", "endn")
    sign = 1 if arm == "endp" else -1
    folder = f.resolve(reader, "natural", RULE, sign, seed)
    cfg = load_json(folder / "fit.json")["config"]
    assert cfg["reader"] == reader and cfg["domain"] == "natural" and cfg["rule"] == RULE
    assert cfg["orientation"] == sign and cfg["seed"] == seed and cfg["design"] == f.b.FROZEN
    digest = f.verify_fit(cfg, folder)[1]
    return folder / "adapter", dict(input=digest, fit_id=folder.name, hashes=f.digest(folder))
