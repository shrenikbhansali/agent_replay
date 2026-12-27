"""Check paired training invariants, independently regrade every choice and compare policies."""

import argparse
import itertools

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import REPORT, RUN
from .banks import load_panel
from .forecast import forecast


def runpath(tag, task, reader, arm, seed):
    return RUN / "pair" / tag / f"{task}_{reader}_{arm}_{seed}"


def read(tag, task, reader, seed, arms):
    bill = []
    links = {}
    scores = {}
    picks = {}
    probs = {}
    x = y = z = p = None
    for arm in arms:
        path = runpath(tag, task, reader, arm, seed)
        receipt = (
            path / "complete.json" if (path / "complete.json").is_file() else path / "recovered.json"
        )
        info = load_json(receipt)
        assert info["sha"] == sha256_file(path / "scores.json")
        assert info["stats"]["adapter"] == sha256_file(path / "adapter/adapter_model.safetensors")
        config = info["args"]
        a, b, c = info["meta"]["triplet"]
        assert (task, reader, arm, seed) == (
            config["task"],
            config["reader"],
            config["arm"],
            config["seed"],
        )
        if p is None:
            p = load_panel(task, models=[a, b, c])
        assert p.hashes == info["meta"]["hashes"]
        x, y, z = p.ok[a], p.ok[c], p.ok[b]
        common = (
            info["bill"],
            info["meta"],
            info["train"],
            {k: v for k, v in config.items() if k != "arm"},
            [
                info["stats"][k]
                for k in ["steps", "lr", "batch", "order", "prompt_digest", "valid", "tokens"]
            ],
        )
        bill.append(common)
        assert bill[0] == common, "Unmatched histories"
        links[arm] = {
            "receipt": receipt.name,
            "sha": sha256_file(receipt),
            "init": info["stats"].get("init"),
        }
        results = load_json(path / "scores.json")
        assert len(results) == 8
        shape = (2, 2, 2, len(x))  # version, slot, serialization, question
        correct = np.zeros(shape, int)
        choice = np.zeros(shape, int)
        conf = np.zeros(shape, float)
        for version, slot, ctx in itertools.product(range(2), repeat=3):
            key = ("old" if not version else "new") + f"_{slot}_{ctx}"
            trial = results[key]
            assert [r["id"] for r in trial] == [str(r["id"]) for r in p.rows]
            chosen = np.array([r["pick"] for r in trial])
            assert np.isin(chosen, [0, 1]).all()
            pv = np.array([r["probs"] for r in trial])
            np.testing.assert_allclose(pv.sum(1), 1.0, atol=1e-5)
            assert np.all(pv.max(1) - pv[np.arange(len(x)), chosen] < 1e-6)
            score = np.where(chosen == slot, x if not version else z, y)
            assert np.array_equal(score, [r["correct"] for r in trial])
            choice[version, slot, ctx] = chosen
            correct[version, slot, ctx] = score
            conf[version, slot, ctx] = pv.max(1)
        scores[arm] = correct
        picks[arm] = choice
        probs[arm] = conf
    assert len({v["init"] for v in links.values() if v["init"] is not None}) <= 1
    return scores, picks, probs, p, bill[0][0], links, (a, b, c)


def metrics(correct, choice, conf, x, y, z):
    gap = (correct[0, 0] - correct[0, 1]) * (x - y)
    gain = correct[1] - correct[0]
    d = {
        "old": correct[0].mean((0, 1)),
        "new": correct[1].mean((0, 1)),
        "slot0": correct[0, 0].mean(0),
        "slot1": correct[0, 1].mean(0),
        "old_order_gap": (correct[0, 0] - correct[0, 1]).mean(0),
        "old_first_choice": (1 - choice[0]).mean((0, 1)),
        "old_stable_identity": (choice[0, 0] != choice[0, 1]).mean(0),
        "old_confidence": conf[0].mean((0, 1)),
        "old_conflict_gap": gap.mean(0),
        "old_gap_md": gap[0],
        "old_gap_xml": gap[1],
        "old_conflict_acc": correct[0].mean((0, 1)) * (x != y),
        "always_upgrade_slot0": gain[0].mean(0),
        "always_upgrade_slot1": gain[1].mean(0),
        "half_slot0_md_minus_xml": (gain[0, 0] - gain[0, 1]) / 2,
        "half_slot1_md_minus_xml": (gain[1, 0] - gain[1, 1]) / 2,
        "full_matched_minus_crossed": (gain[0, 0] + gain[1, 1] - gain[0, 1] - gain[1, 0]) / 2,
    }
    for s, c in itertools.product(range(2), repeat=2):
        d[f"gain_slot{s}_format{c}"] = gain[s, c]
    return d


def summarize(task, reader, tag, seeds, arms, nboot):
    bills = {}
    hashes = {}
    values = {}
    pred = {}
    for seed in seeds:
        scores, picks, probs, p, bill, links, (a, b, c) = read(tag, task, reader, seed, arms)
        bills[seed] = bill
        hashes[seed] = links
        x, y, z = p.ok[a], p.ok[c], p.ok[b]
        for arm in arms:
            metric = metrics(scores[arm], picks[arm], probs[arm], x, y, z)
            for name, v in metric.items():
                values.setdefault((arm, name), []).append(v)
            f = np.stack(
                [forecast(x, y, z, scores[arm][0, :, ctx])["pooled"] for ctx in [0, 1]], axis=1
            )
            pred.setdefault(arm, []).append(((f[:, 0] - f[:, 1]) / 2).tolist())
    for name in metric:
        values["A-B", name] = np.array(values["A", name]) - np.array(values["B", name])
    for name in list(values):
        values[name] = np.array(values[name])
    groups, ix = np.unique(p.cluster, return_inverse=True)
    rng = np.random.default_rng(140203)
    count = len(groups)
    numer = np.eye(count)[ix]
    cluster_draws = rng.multinomial(count, np.ones(count) / count, size=nboot).astype(float)
    seed_draws = rng.multinomial(len(seeds), np.ones(len(seeds)) / len(seeds), size=nboot).astype(float)
    ss = {}
    for (arm, name), v in values.items():
        mask = (x != y) if name.startswith(("old_conflict", "old_gap_")) else np.ones(len(x), bool)
        v = v * mask
        num = v @ numer
        denom = cluster_draws @ (mask @ numer)
        valid = denom > 0
        sim = 100 * ((cluster_draws @ num.T) * seed_draws).sum(1)[valid] / (len(seeds) * denom[valid])
        denom_loco = mask.sum() - mask @ numer
        loco = 100 * ((num.sum(axis=1, keepdims=True) - num).mean(0) / np.maximum(denom_loco, 1))
        summary = dict(
            point=100 * v.mean(0).sum() / mask.sum(),
            per_seed=(100 * v.sum(1) / mask.sum()).tolist(),
            ci90=np.percentile(sim, [5, 95]).tolist(),
            ci95=np.percentile(sim, [2.5, 97.5]).tolist(),
            ci975=np.percentile(sim, [1.25, 98.75]).tolist(),
            loco=[float(loco.min()), float(loco.max())],
        )
        ss.setdefault(arm, {})[name] = summary
    print(task, reader, len(seeds), "seeds", len(x), "n", "old conflicts", sum(x != y))
    for arm in [*arms, "A-B"]:
        print(
            arm,
            {
                k: round(ss[arm][k]["point"], 2)
                for k in [
                    "old",
                    "old_order_gap",
                    "old_conflict_gap",
                    "old_gap_md",
                    "old_gap_xml",
                    "half_slot0_md_minus_xml",
                    "half_slot1_md_minus_xml",
                    "full_matched_minus_crossed",
                ]
            },
        )
    return dict(
        task=task,
        reader=reader,
        pilot=tag,
        seeds=seeds,
        roles=[a, b, c],
        n=len(x),
        n_groups=count,
        n_conflicts=int(sum(x != y)),
        solo_delta=100 * (z - x).mean(),
        fit=bills,
        inputs=hashes,
        forecast_half_deltas=pred,
        stats=ss,
        draws=nboot,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("reader")
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--seeds", default="140201")
    parser.add_argument("--arms", default="A,B,equal")
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    out = REPORT / "pair" / args.tag / f"{args.task}_{args.reader}_{len(seeds)}s.json"
    save_json(
        out,
        summarize(args.task, args.reader, args.tag, seeds, args.arms.split(","), args.draws),
        overwrite=True,
    )
