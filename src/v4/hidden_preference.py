"""Recompute the DPO implicit reward contrast from E1.5's held-out response logps.

One thread. No new model calls, training or access to the archived final reserves.
"""

from itertools import product
import numpy as np
from tiebench import load_json, save_json, sha256_file, hx, model_path
from . import ARCHIVE, REPORT, ROOT, ORAL

TASK = "e15_zephyr_h4_dpo"
PLANSHA = "44a84e12c452ed2387665ae111e71bb323bdb316182dae33a56e6515a1449e11"
E15 = "3533e226e9783639774b09556c00b2d7fa5cd0c9992f80c2378a344d31122caa"
HOME = ARCHIVE / "runs/oral" / TASK
DATA = ORAL / TASK
SOURCE = ROOT / "results/oral" / TASK
ARMS = ("released", "reversed", "random", "tie_aware")
SEEDS = (131601, 131602, 131603)
PANELS = {
    "ties": ("h4_test_actual_270", 270),
    "strict": ("h4_test_strict_1728", 1728),
    "related": ("p1_uf_ties_562", 562),
}
BETA = 0.05
SCALE = 100_000


def archive():
    assert sha256_file(ROOT / "prereg/v4_hidden_preference.md") == PLANSHA
    check = load_json(SOURCE / "checked.json")
    assert check["verified"] and check["n_runs"] == 14
    assert check["summary_sha256"] == E15 == sha256_file(SOURCE / "summary.json")
    master = load_json(SOURCE / "summary.json")
    assert load_json(DATA / "manifest.json") == master["data_manifest"]
    assert (master["data_manifest"]["max_prompt_tok"], master["data_manifest"]["max_total_tok"]) == (
        512,
        1024,
    )
    histories = {}
    identity = {}
    for arm, seed in [("zs_base", 0), ("zd_released", 0), *product(ARMS, SEEDS)]:
        path = HOME / (f"zs_h4_{arm}_s{seed}" if seed else "ref_" + arm)
        done = load_json(path / "complete.json")
        passed = load_json(path / "checked.json")
        assert done["run_id"] == passed["run_id"] == path.name and passed["verified"]
        assert done["scores_sha256"] == passed["scores_sha256"] == sha256_file(path / "scores.json")
        assert done["scores_sha256"] == master["checked_score_digests"][path.name]
        assert done["manifest_sha256"] == sha256_file(DATA / "manifest.json")
        assert done["seed"] == seed and done["arm"] == ("h4_" + arm if seed else arm)
        if seed:
            s = done["train_stats"]
            assert s["beta"] == BETA and s["n_steps"] == 1907 and s["n_pairs_consumed"] == 61024
            keys = (
                "init_adapter_digest",
                "consumed_strict_digest",
                "consumed_tie_unordered_digest",
                "pair_order_digest",
                "n_ties_consumed",
                "n_strict_consumed",
            )
            cert = {k: s[k] for k in keys}
            assert identity.setdefault(str(seed), cert) == cert
        histories[arm, seed] = load_json(path / "scores.json")
    return master, histories, identity


def load_pairs(k):
    paths = {
        "ties": DATA / "test_actual_ties_270.json",
        "strict": DATA / "test_strict_1728.json",
        "related": ORAL / "e13_panels/p1_uf_ties.json",
    }
    rows = load_json(paths[k])
    fields = ("y_early", "y_late") if k == "related" else ("chosen", "rejected")
    assert len(rows) == PANELS[k][1]
    normalize = lambda s: " ".join(s.split())
    prompts = [hx(normalize(v["prompt"])) for v in rows]
    items = [(v[fields[0]], v[fields[1]]) for v in rows]
    pair_ids = [hx([p, sorted(map(normalize, z))]) for p, z in zip(prompts, items, strict=True)]
    cluster = np.array(prompts)
    return rows, items, cluster, pair_ids, sha256_file(paths[k])


def token_check(rows, items, tok):
    # Repeat E1.5 _pair_to_ids. Character lengths are not token counts.
    rendered = [
        tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    counts = lambda texts: np.array(
        list(
            map(len, tok(texts, add_special_tokens=False, truncation=False, padding=False)["input_ids"])
        ),
        int,
    )
    prompt = counts(rendered)
    answers = counts([s + (tok.eos_token or "") for pair in items for s in pair]).reshape(-1, 2)
    kept = np.minimum(answers, 1024 - np.minimum(prompt, 512)[:, None])
    clipped = (prompt > 512) | (kept != answers).any(1)
    assert np.all(kept > 0)
    return kept, clipped


def load_scores(k, rows, histories, lengths):
    array = {}
    for key, data in histories.items():
        records = data[PANELS[k][0]]
        assert [z["id"] for z in records] == [str(r["id"]) for r in rows]
        assert [z["cluster"] for z in records] == [str(r.get("cluster", r["id"])) for r in rows]
        raw = np.array([[z["sum_lp_c"], z["sum_lp_r"]] for z in records], float)
        mean = np.array([[z["mean_lp_c"], z["mean_lp_r"]] for z in records], float)
        assert np.isfinite(raw).all() and (raw <= 0).all()
        if key != ("zd_released", 0):
            err = np.abs(raw - lengths * mean)
            assert (err <= 5.01e-6 + lengths * 5.01e-7).all(), (key, k, err.max())
        array[key] = np.rint(raw * SCALE).astype(np.int64)
    return array


def features(sums, ref, lengths):
    assert sums.shape[-2:] == ref.shape == lengths.shape and (lengths > 0).all()
    diff = lambda x: x[..., 0] - x[..., 1]
    relative = sums - ref
    raw = diff(sums)
    m = diff(relative)
    logit = BETA * m / SCALE
    adj = relative[..., 0] * lengths[:, 1] - relative[..., 1] * lengths[:, 0]
    win = lambda z: 50 * (1 + np.sign(z))
    return dict(
        sum_margin=raw / SCALE,
        raw_win=win(raw),
        reward_win=win(m),
        norm_win=win(adj),
        probability=100 * np.exp(-np.logaddexp(0, -logit)),
        loss=np.logaddexp(0, -logit),
        reward_over_raw=win(m) - win(raw),
        precision_edge=100 * (np.abs(m) <= 2),
        norm_edge=100 * (np.abs(adj) <= lengths.sum(1)),
    )


def pieces(difference, lengths):
    mean = difference / SCALE / lengths
    first = lengths.mean(-1) * (mean[..., 0] - mean[..., 1])
    second = (lengths[:, 0] - lengths[:, 1]) * mean.mean(-1)
    total = (difference[..., 0] - difference[..., 1]) / SCALE
    np.testing.assert_allclose(first + second, total, atol=1e-9)
    return dict(
        weighted_normalized=first,
        common_length=second,
        normalized=mean[..., 0] - mean[..., 1],
        length_balanced_win=50 * (1 + np.sign(mean[..., 0] - mean[..., 1])),
    )


def bootstrap(values, groups, draws=10000):
    """Prompt-cluster and seed resampling preserve pairing across every column."""
    ids, inv = np.unique(groups, return_inverse=True)
    arr = np.stack(list(values.values()), axis=-1)
    seeds, n, cols = arr.shape
    assert n == len(groups) and seeds == 3 and np.isfinite(arr).all()
    num = np.zeros((len(ids), seeds, cols))
    np.add.at(num, inv, arr.transpose(1, 0, 2))
    den = np.bincount(inv).astype(float)
    base = arr.mean(1)
    trial = np.empty((draws, cols))
    rng = np.random.default_rng(145001)
    sw = rng.multinomial(seeds, [1 / seeds] * seeds, size=draws) / seeds
    for b in range(0, draws, 256):
        sub = sw[b : b + 256]
        w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=len(sub)).astype(float)
        actual = (w @ num.reshape(len(ids), -1)).reshape(-1, seeds, cols)
        trial[b : b + len(sub)] = (actual * sub[..., None]).sum(1) / (w @ den)[:, None]
    ci = np.percentile(trial, [2.5, 5, 95, 97.5], axis=0)
    out = {}
    for i, name in enumerate(values):
        loo = (base[:, i].sum() - base[:, i]) / 2
        out[name] = dict(
            point=float(base[:, i].mean()),
            per_seed=base[:, i].tolist(),
            ci95=ci[[0, 3], i].tolist(),
            ci90=ci[[1, 2], i].tolist(),
            leave_seed=[float(loo.min()), float(loo.max())],
        )
    return out


def study(scores, lengths, groups, keep, draws=10000):
    assert keep.dtype == bool and len(keep) == len(groups)
    if not keep.any():
        return {"rows": 0}
    ref = scores["zs_base", 0][keep]
    lengths = lengths[keep]
    arms = {a: np.stack([scores[a, s][keep] for s in SEEDS]) for a in ARMS}
    measurements = {k: features(v, ref, lengths) for k, v in arms.items()}
    stats = {k: {name: float(z.mean()) for name, z in rec.items()} for k, rec in measurements.items()}
    diff = {k: x - measurements["reversed"][k] for k, x in measurements["released"].items()}
    diff.update(pieces(arms["released"] - arms["reversed"], lengths))
    for k in ("tie_aware", "random"):
        diff["released_minus_" + k] = (
            measurements["released"]["reward_win"] - measurements[k]["reward_win"]
        )
        diff[k + "_minus_reversed"] = (
            measurements[k]["reward_win"] - measurements["reversed"]["reward_win"]
        )
    for a in ("released", "reversed"):
        for name in ("precision_edge", "norm_edge"):
            diff[a + "_" + name] = measurements[a][name]
    result = bootstrap(diff, groups[keep], draws)
    return dict(
        rows=int(keep.sum()),
        prompts=len(set(groups[keep])),
        means=stats,
        contrast=result,
        mean_tokens=lengths.mean(0).tolist(),
        same_length=int((lengths[:, 0] == lengths[:, 1]).sum()),
    )


def go():
    from transformers import AutoTokenizer

    master, histories, identity = archive()
    tok = AutoTokenizer.from_pretrained(model_path("zs"), local_files_only=True)
    ids, links, tables = {}, {}, {}
    for k in PANELS:
        rows, items, group, pair_ids, digest = load_pairs(k)
        ids[k] = (set(group), set(pair_ids))
        lengths, clipped = token_check(rows, items, tok)
        scores = load_scores(k, rows, histories, lengths)
        links[k] = dict(raw=digest, counts=hx(lengths.tolist()), clipped=int(clipped.sum()))
        masks = {"all": np.ones(len(rows), bool), "unclipped": ~clipped}
        if k == "related":
            masks["outside_tie_prompts"] = ~np.isin(group, list(ids["ties"][0]))
        tables[k] = {}
        for name, mask in masks.items():
            card = study(scores, lengths, group, mask)
            tables[k][name] = card
            if mask.any():
                print(
                    k,
                    name,
                    card["rows"],
                    card["prompts"],
                    {
                        m: np.round([v["point"], *v["ci95"]], 4).tolist()
                        for m, v in card["contrast"].items()
                        if m
                        in (
                            "reward_win",
                            "raw_win",
                            "norm_win",
                            "probability",
                            "sum_margin",
                            "weighted_normalized",
                            "common_length",
                        )
                    },
                    flush=True,
                )
    contrast = tables["ties"]["all"]["contrast"]
    control = tables["strict"]["all"]["contrast"]["reward_win"]["ci90"]
    old = master["paired_contrasts"]["h4_released_minus_h4_reversed"]["t270_sum_margin_diff"]
    np.testing.assert_allclose(contrast["sum_margin"]["point"], old["point"], atol=1e-6)
    release = contrast["reward_win"]
    outcome = dict(
        larger=contrast["reward_over_raw"]["point"] > 0,
        substantial=release["point"] >= 5 and release["ci95"][0] > 0,
        strict_equivalence=control[0] >= -2 and control[1] <= 2,
    )
    print("criteria", outcome, "strict", control)
    collides = {
        k: dict(prompts=len(ids[k][0] & ids["related"][0]), pairs=len(ids[k][1] & ids["related"][1]))
        for k in ("ties", "strict")
    }
    print("overlap", collides)
    save_json(
        REPORT / "hidden_preference.json",
        dict(
            plan=PLANSHA,
            source=E15,
            sources=links,
            history=identity,
            arms=list(ARMS),
            seeds=list(SEEDS),
            beta=BETA,
            draws=10000,
            overlap=collides,
            results=tables,
            outcome=outcome,
        ),
        overwrite=True,
    )


if __name__ == "__main__":
    go()
