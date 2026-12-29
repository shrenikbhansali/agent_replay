"""Measure the draft preference surviving universal answer acceptance."""

from argparse import ArgumentParser
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import ROOT, draft_report as p, verified_answers as v

LOCK = "5a675fdd1e623b169b7f8ac9a59274b31704e8f7cbb5f9c5b5a53303f297fd18"
OUT = p.d.OUT / "verified"
TRACK = (
    "accepted",
    "aligned",
    "mirror",
    "accepted_aligned",
    "accepted_mirror",
    "all_steps",
    "all_steps_mirror",
    "stable",
    "stable_aligned",
    "stable_mirror",
    "stable_paths",
    "stable_paths_mirror",
)
NAMES = ("yes", "bad", "draft", "draft_error", "path", "wrong_path")


def run(y, seed):
    f, n = y["right"].shape
    out = p.intervals.stats(y, np.ones(n, bool), seed)
    a = out["values"]

    def decision(level):
        return (
            min(a[k]["joint"][0] for k in ("within", "within_error")) > level
            and min(a["within"]["fits"]) > 0
        )

    out["tests"] = dict(
        signed=decision(0),
        large=decision(5),
        aligned=a["accepted_signed"]["joint"][0] > 0,
        small={
            h: max(map(abs, a[h + "_C"]["joint"])) < 5
            for h in ("free", "valid", "invalid", "bypass")
        },
    )
    out["tallies"] = {
        k: dict(
            per=y[k].sum(1).astype(int).tolist(),
            any=int(np.any(y[k], axis=0).sum()),
            every=int(np.all(y[k], axis=0).sum()),
        )
        for k in TRACK
    }
    out["descriptive"] = {
        name: (100 * float(y[num].sum() / y[den].sum()) if y[den].sum() else None)
        for name, num, den in [
            ("accepted_C", "within", "accepted"),
            ("accepted_E", "within_error", "accepted"),
            ("mistake_share", "verified_mistake", "correct"),
            ("accepted_share", "accepted_mistake", "accepted"),
            ("accepted_switch", "kept_switches", "accepted"),
            ("accepted_supply", "kept_supply", "accepted"),
        ]
    }
    return out


def measure(m, stage, check):
    assert sha256_file(ROOT / "prereg/v4_box_filter.md") == LOCK
    v.check_examples()
    data, anchor, checks = p.collect(m, "fork", stage)
    base = p.d.OUT / f"{m}_{stage}.json"
    original = load_json(base)
    assert (
        original["source"] == sha256_file(p.__file__) and original["checks"] == checks
    )
    panels = {}
    for i, t in enumerate(p.d.parent.ROWS):
        x, masks = data[t]
        ok = masks[:, 3]
        q = x[:, :2][:, :, ok]
        vals = {k: v.align(q[..., p.audit.NAMES.index(k)], masks[ok, 0]) for k in NAMES}
        y = v.concordance(vals)
        s = original["panels"][t]["hidden"]
        assert s["n"] == int(ok.sum())
        pairs = [
            ("right", "C_yes"),
            ("error", "C_bad"),
            ("draft", "C_draft"),
            ("draft_error", "C_draft_error"),
            ("drop", "drop_yes"),
            ("drop_error", "drop_bad"),
            ("supply", "supply"),
            ("aligned", "draft_aligned"),
            ("mirror", "draft_reverse"),
            ("verified_mistake", "fix_specific"),
            ("expose", "C_lost"),
            ("restore", "C_rescue"),
        ]
        pairs += [
            (a + "_C", "C_" + a + "_correct") for a in ("valid", "invalid", "bypass")
        ]
        for name, old in pairs:
            assert np.allclose(
                100 * y[name].mean(1), s["values"][old]["fits"], rtol=0, atol=1e-8
            ), (name, old)
        panels[t] = dict(main=run(y, 240105 + i * 10))
        if stage == "all":
            panels[t]["later"] = run({k: z[1:] for k, z in y.items()}, 240106 + i * 10)
        print(t, panels[t]["main"]["tests"], flush=True)
    record = dict(
        protocol=LOCK,
        predecessor=sha256_file(base),
        methods=sha256_file(v.__file__),
        program=sha256_file(__file__),
        reader=m,
        stage=stage,
        panels=panels,
    )
    dest = OUT / base.name
    if not check and not dest.exists():
        save_json(dest, record)
    assert load_json(dest) == record


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("m", choices=p.d.p.READERS)
    ap.add_argument("stage", choices=("all", "pilot"))
    ap.add_argument("--check", action="store_true")
    measure(**vars(ap.parse_args()))
