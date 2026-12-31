"""HotpotQA C-only localization. Run with fit, promote the seal, then assess.

All internal slot IDs refer to historical priority positions. A restricted
choice of -1 denotes an empty menu. Outcomes enter values() only, after
the CLI authenticates all three seals. Report EM fractions per question.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from rank2 import hotpot_fit as main_fit, hotpot_secondary as secondary
from rank2.hotpot_fit import p, hc
from rank2.hotpot_stats import Cluster

SEAL = p.PREREG / "rank2_hotpot_where.json"
RESULT = p.DIR / "hotpot_where.json"
METHODS = ("raw/r", "raw/q", "trained/r", "trained/q", "learned")


def pins():
    files = [secondary.SEAL, p.PREREG / "rank2_where.md", Path(__file__).resolve()]
    files.extend(p.ROOT / "rank2" / (k + ".py") for k in
                 ("hotpot_fit", "hotpot_calibrate", "hotpot_grade", "hotpot_stats", "veto_nq"))
    return {**secondary.pins(), **{str(f.relative_to(p.ROOT)): p.sha(f) for f in files}}


@dataclass(frozen=True)
class Actions:
    seq: np.ndarray
    groups: np.ndarray
    marked: np.ndarray
    picks: dict
    digest: str


def _digest(seq, marked, picks):
    h = hashlib.sha256(b"hotpot-where-c-v1\n")
    for name, arr in [("order", seq), ("marked", marked), *sorted(picks.items())]:
        h.update(json.dumps([name, list(arr.shape), list(p.TAGS)]).encode() + b"\n")
        h.update(np.ascontiguousarray(arr, dtype="<i4").tobytes())
    return h.hexdigest()


def restrict(pred, marked):
    """Scores on the original full bank, with eligibility applied last."""
    assert pred.shape == marked.shape and np.isfinite(pred).all() and marked.dtype == bool
    score = np.where(marked, -np.inf, pred)
    return np.where(marked.all(2), -1, score.argmax(2))


def prepare(primary, extra):
    """Reconstruct cold-bank fitted scores and verify all unconstrained winners."""
    train, test, history, (_, trained, _) = primary
    other, order, bound, _ = extra
    y = history["answers"].astype(float)
    seq, mu, _ = hc._priority(y)
    assert other is test and np.array_equal(seq, order) and np.array_equal(seq, trained.order)
    assert trained.tags == p.TAGS and p.MODES == "co" and p.ARMS == "qre"
    assert hc._digest(seq, p.TAGS, trained.picks, trained.n) == trained.sha256
    train_c, test_c = [hc._bank(hc._validate(side, p.TAGS, seq), 0) for side in (train, test)]
    n = len(test["groups"])

    # The same union as the secondary raw exclusion, including normalized empty matches.
    norm = np.frompyfunc(p.grade.normalize, 1, 1)
    answers = norm(test["answers"][:, seq, 0])
    direct = norm(test["direct"][:, :, :2])
    marked = (answers[:, None, :, None] == direct[:, :, None, :]).any(3)
    assert np.array_equal(marked, bound["cr"].marked)
    x = hc.v.features(train_c, seq, mu)[0]
    held = {w: hc.v.features(test_c, seq[:w], mu)[0] for w in (4, 8)}

    def predict(key):
        def features(data, menu, z):
            return z if key is None else hc.v.richer(data, menu, z, key)
        fit = hc.v.logistic(features(train_c, seq, x), y[:, seq, 0],
                            np.ones(len(y)), ridge=hc.RIDGE)
        return {w: fit(features(test_c, seq[:w], z)) for w, z in held.items()}

    cheap = predict(None)
    rich = {a: [predict((a, tag)) for tag in p.TAGS] for a in "qr"}
    picks = {}
    for w in (4, 8):
        original = trained.picks["c"][w]
        scores = {"learned": np.repeat(cheap[w][:, None, :], 3, axis=1)}
        for a in "qr":
            scores["trained/" + a] = np.stack([s[w] for s in rich[a]], axis=1)
            scores["raw/" + a] = np.stack([test_c.scores[a, t][:, seq[:w]] for t in p.TAGS], 1)
        for name, z in scores.items():
            assert z.shape == (n, 3, w) and np.isfinite(z).all()
            ids = z.argmax(2)
            key = name.replace("trained/", "full/").replace("raw/", "max/")
            expected = original[key]
            if name == "learned":
                expected = np.repeat(expected[:, None], 3, 1)
            assert np.array_equal(seq[ids], expected), "unrestricted policy drift: " + name
            picks[f"{w}/" + name] = ids
            if w == 8 and not name.startswith("raw/"):
                picks["restricted/" + name] = restrict(z, marked)
    sha = _digest(seq, marked, picks)
    report = dict(actions=sha, calibration=trained.sha256, exclusion=bound["cr"].receipt["sha256"],
                  n=n, groups=len(set(test["groups"])), tags=list(p.TAGS), mode="c")
    return report, Actions(seq, test["groups"], marked, picks, sha)


def values(actions, em):
    """Unconditional question contributions. Average the three judges only after gating."""
    a = actions
    assert _digest(a.seq, a.marked, a.picks) == a.digest
    y = np.asarray(em["answers"], float)[:, a.seq, 0]
    d = np.asarray(em["direct"], float)[:, :, :2]
    assert np.isin(y, [0, 1]).all() and np.isin(d, [0, 1]).all()
    assert y.shape == (len(a.groups), 8) and d.shape == (len(y), 3, 2)
    good = y.astype(bool)
    covered = good[:, :4].any(1)
    new = ~covered & good.any(1)
    out = {"coverage/4": covered.astype(float), "coverage/8": good.any(1).astype(float),
           "coverage/new": new.astype(float)}
    scores = {}
    for key, ids in a.picks.items():
        assert ids.shape == (len(y), 3)
        if key.startswith("restricted/"):
            assert np.array_equal(ids < 0, a.marked.all(2))
            assert not (np.take_along_axis(a.marked, ids[:, :, None], 2)[:, :, 0] & (ids >= 0)).any()
        scores[key] = np.where(ids < 0, 0., np.take_along_axis(y, ids, axis=1))
        out[key] = scores[key].mean(1)
    for key in METHODS:
        x4, x8 = scores["4/" + key], scores["8/" + key]
        assert not x4[~covered].any()
        for label, z in (("repair", np.maximum(x8-x4, 0.)), ("damage", np.maximum(x4-x8, 0.)),
                         ("short", x4), ("level", x8), ("delta", x8-x4)):
            stem = key + "/" + label
            out[stem] = z.mean(1)
            out[stem + "/covered"] = covered * out[stem]
            out[stem + "/uncovered"] = (~covered) * out[stem]
        assert np.allclose(out[key + "/delta"], out[key + "/repair"] - out[key + "/damage"])
        assert np.array_equal(out[key + "/repair/uncovered"], out[key + "/level/uncovered"])

    for key, left, right in (("raw/r-q", "raw/r", "raw/q"),
                             ("trained/r-q", "trained/r", "trained/q"),
                             ("trained/r-learned", "trained/r", "learned")):
        gap4 = scores["4/" + left] - scores["4/" + right]
        gap8 = scores["8/" + left] - scores["8/" + right]
        for label, x in (("short", gap4), ("level", gap8), ("delta", gap8-gap4)):
            stem = key + "/" + label
            out[stem] = x.mean(1)
            out[stem + "/covered"] = covered * out[stem]
            out[stem + "/uncovered"] = (~covered) * out[stem]
        missing = out[key + "/level/uncovered"]
        assert np.array_equal(missing, out[key + "/delta/uncovered"])
        # For either contrast the uncovered contribution lies between minus the
        # comparator's total repair mass and the focal policy's total repair mass.
        # Each side is also bounded by newly covered mass, even pointwise.
        assert (missing <= np.minimum(new, out[left + "/repair"])).all()
        assert (-missing <= np.minimum(new, out[right + "/repair"])).all()

    both_wrong = (d == 0).all(2)
    event = covered[:, None] & both_wrong
    unmarked_correct = ~a.marked & good[:, None, :]
    # Hotpot EM has a single normalized reference class.
    assert np.array_equal(unmarked_correct, both_wrong[:, :, None] & good[:, None, :])
    assert np.array_equal(event, unmarked_correct[:, :, :4].any(2))
    out["restricted/event"] = event.mean(1)
    out["restricted/eligible"] = (~a.marked).any(2).mean(1)
    out["restricted/both_wrong"] = both_wrong.mean(1)
    r = scores["restricted/trained/r"]
    for label, comparator in (("q", "trained/q"), ("learned", "learned")):
        gap = r - scores["restricted/" + comparator]
        stem = "restricted/r-" + label
        out[stem] = gap.mean(1)
        out[stem + "/event"] = (gap * event).mean(1)
        out[stem + "/other"] = (gap * ~event).mean(1)
    out["direct_r"] = d[:, :, 1].mean(1)
    out["trained/r-direct_r"] = (scores["8/trained/r"] - d[:, :, 1]).mean(1)
    return out


def assess(actions, em):
    cluster = Cluster(actions.groups)
    stats = cluster.stats(values(actions, em))
    keys = ["restricted/r-q/event", "restricted/r-learned/event"]
    return dict(metric="em", stats=stats,
                both_lower_above_one_point=all(stats[k]["ci"][0] > .01 for k in keys),
                trained_above_direct=stats["trained/r-direct_r"]["mean"] > 0,
                trained_lower_above_direct=stats["trained/r-direct_r"]["ci"][0] > 0)


def signed(path):
    assert path.is_file() and not path.is_symlink()
    digest = p.sha(path)
    record = json.loads(path.read_bytes())
    assert record["job"].isdigit() and p.sha(path) == digest
    return digest, record


def run(mode, job):
    """Authenticate prior seals and reproduce their actions before requesting any test grades."""
    if not __debug__ or mode not in ("fit", "assess") or not job.isdigit():
        raise RuntimeError("expected fit or assess under assertions in a batch job")
    if mode == "fit":
        assert not SEAL.exists() and not p.ASSESS.exists()
    else:
        digest, prior = signed(SEAL)
    forecast, primary_lock = signed(p.LOCK)
    secondary_sha, secondary_lock = signed(secondary.SEAL)
    hashes = pins()
    assert secondary_lock["pins"] == secondary.pins() and secondary_lock["forecast"] == forecast
    if mode == "assess":
        assert prior["forecast"] == forecast and prior["secondary"] == secondary_sha
        assert prior["pins"] == hashes
    fresh, lock, primary = main_fit.replay()
    assert fresh == forecast and lock == primary_lock
    report, extra = secondary.prepare(primary)
    assert secondary_lock == dict(job=secondary_lock["job"], pins=secondary.pins(),
                                  forecast=forecast, **report)
    summary, actions = prepare(primary, extra)
    frozen = dict(pins=hashes, forecast=forecast, secondary=secondary_sha, **summary)
    assert pins() == hashes and p.sha(p.LOCK) == forecast and p.sha(secondary.SEAL) == secondary_sha
    if mode == "fit":
        assert not SEAL.exists() and not p.ASSESS.exists()
        return dict(job=job, **frozen)

    assert prior == dict(job=prior["job"], **frozen) and p.sha(SEAL) == digest
    print("PASS sealed actions", digest, flush=True)
    em = p.grades(primary[1], False)["em"]
    result = assess(actions, em)
    assert p.sha(SEAL) == digest and pins() == hashes
    return dict(job=job, seal=digest, **frozen, **result)


def main(mode):
    job = os.environ["SLURM_JOB_ID"]
    path = SEAL if mode == "fit" else RESULT
    target = Path(os.environ["RANK_PRIVATE"]) / path.name
    assert not target.exists() and not path.exists()
    record = run(mode, job)
    assert record["pins"] == pins() and not target.exists() and not path.exists()
    p.gen.atomic(target, record)
    assert json.loads(target.read_bytes()) == record
    print("PASS", target.name, p.sha(target), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
