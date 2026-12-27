"""Compare strict accuracy by raw UltraFeedback source order, across matched DPO fits."""

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, model_path
from . import REPORT, NEW
from . import hidden_preference as h
from . import uf_join as u

COLS = ("reward_win", "raw_win", "norm_win", "probability")
DRAW = 10000
PRIOR = REPORT / "hidden_preference.json"
DEST = REPORT / "hidden" / "source_effect.json"


def matrices(k, data, tok):
    rows, items, groups, _, digest = h.load_pairs(k)
    prior = load_json(PRIOR)
    assert h.E15 == prior["source"] and h.PLANSHA == prior["plan"]
    lengths, clip = h.token_check(rows, items, tok)
    info = prior["sources"][k]
    assert digest == info["raw"] and hx(lengths.tolist()) == info["counts"]
    scores = h.load_scores(k, rows, data, lengths)
    panels = {}
    for arm in h.ARMS:
        raw = np.stack([scores[arm, s] for s in h.SEEDS])
        vals = h.features(raw, scores["zs_base", 0], lengths)
        panels[arm] = np.stack([vals[name] for name in COLS], axis=-1)
        for j, name in enumerate(COLS):
            assert (
                abs(panels[arm][:, :, j].mean() - prior["results"][k]["all"]["means"][arm][name]) < 1e-7
            )
    return panels, groups, lengths, clip


def estimate(point, samples):
    assert point.shape[0] == 3 and np.isfinite(samples).all()
    rec = dict(
        point=float(point.mean()),
        per_seed=point.tolist(),
        leave_seed=[float((point.sum() - point.max()) / 2), float((point.sum() - point.min()) / 2)],
    )
    for a, label in ((5, "ci90"), (2.5, "ci95"), (1.25, "ci975")):
        rec[label] = np.percentile(samples, [a, 100 - a]).tolist()
    return rec


def compare(values, group, early, draws=DRAW):
    """Fair average over two strata and fixed observed mixture. Same fit draws."""
    assert values.shape == (3, len(group), len(COLS))
    assert len(set(group)) == len(group) and len(early) == len(group)
    assert early.dtype == bool and 0 < early.sum() < len(early)
    rng = np.random.default_rng(142871)
    sw = rng.multinomial(3, [1 / 3] * 3, size=draws) / 3

    def one(mask):
        v = values[:, mask]
        n = int(mask.sum())
        data = v.transpose(1, 0, 2).copy().reshape(n, -1)
        samples = np.empty((draws, len(COLS)))
        for start in range(0, draws, 250):
            w = sw[start : start + 250]
            resample = rng.multinomial(n, np.full(n, 1 / n), size=len(w)).astype(float)
            means = (resample @ data / n).reshape(len(w), 3, len(COLS))
            samples[start : start + len(w)] = (means * w[:, :, None]).sum(1)
        return v.mean(1), samples

    a, x = one(early)
    b, y = one(~early)
    w = early.mean()
    result = {}
    for k, means, d in [
        ("better_first", a, x),
        ("better_last", b, y),
        ("balanced_early", (a - b) / 2, (x - y) / 2),
        ("overall", w * a + (1 - w) * b, w * x + (1 - w) * y),
    ]:
        result[k] = {label: estimate(means[:, j], d[:, j]) for j, label in enumerate(COLS)}
    return result


def weighted(v, keys):
    counts = {}
    for name in sorted(set(keys)):
        mask = np.array([x == name for x in keys], bool)
        counts[name] = v[:, mask].mean(1)
    return np.stack(list(counts.values())).mean(0).tolist()


def diagnostics(shift, mask, order, exposure, rows):
    def summarize(who, sign):
        if not who.any():
            return dict(n=0)
        a = shift[:, who] * sign[who][None, :]
        pairs = ["/".join(sorted(r["models"])) for flag, r in zip(who, rows, strict=True) if flag]
        tags = [r["corpus"] for flag, r in zip(who, rows, strict=True) if flag]
        return dict(
            n=int(who.sum()),
            point=float(a.mean()),
            per_seed=a.mean(1).tolist(),
            by_corpus=weighted(a, tags),
            by_pair=weighted(a, pairs),
            pairs=len(set(pairs)),
            corpora=len(set(tags)),
        )

    vals = {}
    e = np.sign(exposure)
    direction = 2 * order.astype(int) - 1
    for k, v, s in [
        ("earlier", mask, direction),
        ("exposed", mask & (e != 0), e),
        ("large", mask & (abs(exposure) >= 1), e),
        ("small", mask & (abs(exposure) < 1) & (e != 0), e),
        ("equal", mask & (e == 0), direction),
    ]:
        vals[k] = summarize(v, s)
    return vals


def card(k, panels, group, lengths, clipped, rows, draws=DRAW):
    delta = panels["released"] - panels["reversed"]
    assert len(group) == len(rows)
    attr = lambda field: np.array([r.get(field, False) for r in rows], bool)
    matched = attr("found")
    unique = attr("unique")
    fail = attr("discrepancy")
    assert not (unique & fail).any()
    order = np.array([r["found"] and r["slot"][0] < r["slot"][1] for r in rows])
    exposure = np.array([r.get("exposure", 0.0) for r in rows])
    literal = attr("mentions")
    overlap = attr("train_overlap")
    similar = 4 * lengths.max(1) <= 5 * lengths.min(1)
    checks = dict(
        unique=unique,
        first_match=matched,
        no_overlap=unique & ~overlap,
        anonymous=unique & ~literal,
        comparable=unique & similar,
        unclipped=unique & ~clipped,
        conservative=unique & ~literal & similar & ~clipped & ~overlap,
    )
    if k == "strict":
        gap = np.array([r.get("score_gap", 0) for r in rows])
        assert np.all(gap[unique] > 0)
        checks["one_point"] = unique & (gap == 1)
        checks["wider"] = unique & (gap > 1)
    else:
        checks["early_no_finer_advantage"] = unique & np.array(
            [r.get("fine_gap", 0) <= 0 for r in rows]
        )
    out = {}
    for name, mask in checks.items():
        info = diagnostics(delta[:, :, 0], mask, order, exposure, rows)
        if k == "strict" and mask.any() and order[mask].any() and not order[mask].all():
            early, late = mask & order, mask & ~order
            info["n_early"] = int(early.sum())
            info["n_late"] = int(late.sum())
            info["effect"] = (
                compare(delta[:, mask], group[mask], order[mask], draws)
                if name == "unique"
                else {
                    key: float(delta[:, z, 0].mean())
                    for key, z in (("better_first", early), ("better_last", late))
                }
            )
            info["accuracy"] = {
                a: [float(data[:, z, 0].mean()) for z in (early, late)] for a, data in panels.items()
            }
            info["flips"] = {
                key: dict(
                    to_correct=(delta[:, z, 0] > 0).sum(1).tolist(),
                    to_incorrect=(delta[:, z, 0] < 0).sum(1).tolist(),
                    half=(abs(delta[:, z, 0]) == 50).sum(1).tolist(),
                )
                for key, z in (("early", early), ("late", late))
            }
        out[name] = info
    return out


def run():
    from transformers import AutoTokenizer

    assert sha256_file(u.PLAN) == u.PRE
    matches = u.read()
    _, data, _ = h.archive()
    tok = AutoTokenizer.from_pretrained(model_path("zs"), local_files_only=True)
    records = {}
    for k in h.PANELS:
        panels, group, lengths, clip = matrices(k, data, tok)
        records[k] = card(k, panels, group, lengths, clip, matches[k])
        main = records[k]["unique"]
        if k == "strict":
            for arm, result in main["effect"].items():
                print(arm, result["reward_win"], flush=True)
        print(
            k,
            {
                label: (main[label]["n"], round(main[label].get("point", 0), 3))
                for label in ("earlier", "exposed", "large", "small", "equal")
            },
            flush=True,
        )
        # Local, never publish. Recheck identifiers and shapes on every use.
        dst = NEW / "hidden" / (k + "_orientation.npz")
        np.savez(dst, group=group, lengths=lengths, clipped=clip, digest=sha256_file(u.CARD), **panels)
    z = records["strict"]["unique"]["effect"]
    lower, upper = z["overall"]["reward_win"]["ci90"]
    de = z["better_first"]["reward_win"]
    dl = z["better_last"]["reward_win"]
    contrast = z["balanced_early"]["reward_win"]
    tests = dict(
        direction=de["point"] > 0 and dl["point"] < 0,
        strict_equivalence=lower >= -2 and upper <= 2,
        contrast=contrast["ci95"][0] > 0,
        opposite=de["ci975"][0] > 0 and dl["ci975"][1] < 0,
    )
    print(tests)
    save_json(
        DEST,
        dict(
            plan=u.PRE,
            alignment=sha256_file(u.CARD),
            prior=sha256_file(PRIOR),
            records=records,
            tests=tests,
            draws=DRAW,
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    run()
