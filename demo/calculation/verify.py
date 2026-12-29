"""Offline consistency checks for the blinded scores and the training example."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import evaluate
import verified_answers
import numpy as np

import arithmetic_language as language
import masking
import scoring
import treatment
import one_step

BASE = Path(__file__).resolve().parent


def files():
    hashes = (BASE / "SHA256SUMS").read_text().splitlines()
    assert len(hashes) == len({x[66:] for x in hashes})
    for row in hashes:
        name = row[66:]
        assert name == Path(name).name and row[64:66] == "  "
        assert sha256((BASE / name).read_bytes()).hexdigest() == row[:64], name
    return len(hashes)


def toy():
    # Same final line. Different intermediates and lengths.
    a = language.parse("6 * (7 + 3)")
    b = language.parse("6 * 7 + 6 * 3")
    assert treatment.render(a.steps) == "10\n60"
    assert treatment.render(b.steps) == "42\n18\n60"
    assert language.parse("13*8").final == 104 and language.parse("13+8").final == 21
    assert language.parse("3/0").status == "undefined"
    assert language.parse("21").status == "number"
    assert scoring.parse({"raw": "21", "ended": False})[0] == ()
    assert scoring.parse({"raw": "21\n104", "ended": True})[0] == (21, 104)
    assert scoring.parse({"raw": "101\nother 104", "ended": True})[0] == ()
    # Character tokens are for this demonstration only.
    x, y = (list(treatment.render(z.steps) + "!") for z in (a, b))
    masks, _, j = masking.credit_masks(x, y, True)
    assert j == 0 and x[-3:] == y[-3:]
    assert [row[j] for row in masks["forkF"]] == [2, 0, 0, 2]
    assert [row[j] for row in masks["forkL"]] == [0, 2, 2, 0]
    for k in ("forkF", "forkL", "nextF", "nextL", "sym"):
        m = masks[k]
        for u, v in ((0, 1), (2, 3)):
            assert np.all(np.array(m[u]) + np.array(m[v]) == 2)
            assert m[u][-3:] == m[v][-3:] == [1] * 3
    # The loss difference equals a contrast of logit differences for arbitrary logits.
    logits = np.array([[0.2, 1.1, 2.1], [-1.6, 1.2, 3.9]])
    losses = np.logaddexp.reduce(logits, axis=1)[:, None] - logits
    lhs = 0.0
    for i in range(4):
        lhs += (masks["forkF"][i][j] - masks["forkL"][i][j]) * losses[i % 2, i // 2]
    delta = logits[:, 0] - logits[:, 1]
    assert np.isclose(lhs, -2 * (delta[0] - delta[1]))
    # A shared prefix can have internal disagreement beyond the first printed character.
    vv, _, k = masking.credit_masks(list("21\n60!"), list("24\n60!"), True)
    assert k == 1 and vv["forkF"][0][0:3] == [1, 2, 1]
    # Both labels absent from the actual test prompt.
    item = dict(
        a=13,
        b=8,
        yes="*",
        no="+",
        right=104,
        wrong=21,
        q="Eight packs of 13 cards. How many cards?",
    )
    assert all(
        one_step.prompt(item, m, 0) != one_step.prompt(item, m, 1)
        for m in one_step.MODES
    )
    print("Verified the example, token conservation, loss identity and strict grades.")


def check_comparison():
    a = np.array([1.0, 0.0])[None, None, :]
    b = 1 - a

    def check(pos, neg, sign):
        answer = np.stack([pos, neg])
        measures = evaluate.compare(answer, 1 - answer)
        assert measures["C"].item() == measures["W"].item() == sign
        assert measures["pair"].item() == (sign > 0)
        assert measures["mirror"].item() == (sign < 0)

    check(a, b, 1)
    check(b, a, -1)
    assert evaluate.compare(np.stack([a, a]), np.stack([b, b]))["C"].item() == 0


def check_extra():
    """Predict all eight answers given a rule; then reverse both histories."""
    a = np.zeros((1, 3, 2, 2, 2, 2))
    b = a.copy()
    a[:, :, 0, :, :, 0] = 1
    b[:, :, 0, :, :, 1] = 1
    a[:, :, 1] = b[:, :, 1] = 1
    for sign in (1, -1):
        t = {
            "grade": {},
            "prob": {},
            "masks": dict(initial=np.ones(3, bool), unique=np.ones(3, bool)),
        }
        for w, v in zip(("forkF", "forkL"), (a, b) if sign == 1 else (b, a)):
            t["grade"][w] = dict(correct=v, wrong=1 - v, last=v)
            t["prob"][w] = dict(one_token=v, bad_one_token=1 - v)
        scores = evaluate.instructions(t, False, "add", 0)
        for z, q in (
            ("cases", "correct"),
            ("cases", "wrong"),
            ("initial", "one_token"),
            ("initial", "bad_one_token"),
        ):
            assert scores[z][q + "_interaction"]["mean"] == 100 * sign
            assert scores[z][q + "_direct_effect"]["mean"] == 0
        assert scores["cases"]["work_predicted"]["mean"] == 100 * (sign == 1)
    # A synthetic writer follows the favored proposal in the draft, then always corrects it.
    m = np.array([0, 1, 1], bool)
    x = {
        "masks": dict(s0=m, s1=~m, use=np.ones(3, bool), hidden=np.ones(3, bool)),
        "score": {},
    }
    for w in ("forkF", "forkL", "sym"):
        right = np.ones((1, 3, 2, 4))
        right[..., 2] = 0
        v = right.copy()
        v[..., 0] = np.stack([m, ~m], -1)[:, :: -1 if w == "forkL" else 1]
        x["score"][w] = dict(
            yes=right,
            bad=1 - right,
            draft=v,
            draft_error=1 - v,
            verbose=right,
            verbose_right=right,
            verbose_bad=1 - right,
            box=right,
            capped=1 - right,
            loose=right,
            loose_wrong=1 - right,
            numeric=right,
            numeric_right=right,
            numeric_bad=1 - right,
            block=right,
        )
    stats = evaluate.explanations(x, "draft", 0)["conflicts"]
    assert stats["C"]["mean"] == 0
    for k in ("drop", "drop_bad", "draft_pair", "supply", "swap"):
        assert stats[k]["mean"] == 100
    assert stats["fix"]["mean"] == 50


def score_checks(allow_pilot=False):
    manifest = json.loads((BASE / "panels_grade.json").read_text())
    assert allow_pilot or not manifest["pilot"]
    assert list(one_step.MODES) == manifest["prompts"]
    assert manifest["version"] == 2
    # Unequal cluster sizes: a resample must contain two groups, weighted by
    # their constituent questions. Fit x question counts are never treated as iid.
    toy = np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    test = evaluate.estimates(
        dict(test=toy), replicates=1000, groups=np.array([[1, 0], [0, 1], [0, 1]])
    )["test"]
    assert np.isclose(test["mean"], 200 / 3) and test["adjusted"] == [0.0, 100.0]
    inputs = {}
    sizes = {"gsm": 1319, "svamp": 1000, "tab": 5710}
    one_sizes = {"svamp": 270, "singleop": 417, "asdiv": 568}
    for key, schema in manifest["files"].items():
        kind, m, t = key.split("-")
        x = evaluate.read(key)
        inputs[key] = x
        if kind in ("one", "paired", "ordinary"):
            n = one_sizes[t]
            for a, values in x["grade"].items():
                valid = values["correct"] + values["wrong"] + values["other"]
                flag = valid + values["multiple"] + values["invalid"] + values["cap"]
                assert flag.shape[1:] == (n, 6, 2) and (flag == 1).all()
                assert (values["string"] <= values["correct"]).all()
                assert (values["wrong_string"] <= values["wrong"]).all()
                p = x["prob"][a]
                for u, v in (("mass", "bad_mass"), ("one_token", "bad_one_token")):
                    assert (p[u] + p[v] <= 1 + 2 / 65535).all()
                if "relative" in p:
                    odds = x["odds"][a]["log_odds"]
                    assert (
                        np.max(abs(p["relative"] - np.exp(-np.logaddexp(0, -odds))))
                        < 0.00015
                    )
        elif kind in ("path", "trace", "transfer", "stock"):
            assert len(x["masks"]["hidden"]) == sizes[t]
            if kind != "transfer":
                assert (
                    x["masks"]["hidden"].sum() == dict(gsm=247, svamp=181, tab=496)[t]
                )
            if kind in ("path", "trace"):
                v = x["validity"]
                assert (v["permissive"] >= v["executable"]).all()
                assert (v["both_bad_unseen"] <= ~v["permissive"]).all()
        elif kind in ("word", "whole", "draft", "free"):
            hidden = x["masks"]["hidden"]
            assert hidden.sum() == dict(gsm=247, svamp=181, tab=496)[t]
            if kind == "free":
                assert hidden.all()
            else:
                assert x["masks"]["use"].sum() == min(
                    sizes[t], 1000 if t == "tab" else 1319
                )
                assert (hidden | x["masks"]["use"]).all()
                assert manifest["pilot"] or "stock" in x
            for z in x["score"].values():
                assert (z["yes"] + z["bad"] <= z["box"]).all()
                assert (z["verbose_right"] <= z["yes"]).all()
                if kind == "draft":
                    assert (z["draft"] + z["draft_error"] <= z["block"]).all()
                    assert z["block"].shape[-2:] == (2, 4)
                    assert (z["block"][:, hidden, :, 1:3] == 1).all()
                    assert (z["block"][:, :, :, 3] == 0).all()
        elif kind in ("grad", "adam"):
            assert schema["arms"] == ["JF", "JL", "KF", "KL"]
            tr = evaluate.control_steps(x, kind)
            assert tr["active"] and len(tr["exposed"]) in (1, 3)
            n = len(tr["active"])
            assert ("groups" in x) == (t in ("bird", "spider"))
            for q, values in x["grade"].items():
                assert values["right"].shape[:1] == (n,)
                assert values["right"].shape[-1] == 2
                if t in sizes:
                    assert (
                        values["right"].shape[1] == dict(svamp=181, gsm=247, tab=496)[t]
                    )
                elif t == "apps":
                    assert values["right"].shape[1] == 192
            if t in ("bird", "spider"):
                groups = np.stack(list(x["groups"].values()), 1)
                assert (groups.sum(1) == 1).all()
                assert (groups.sum(0) > 0).all()
        elif kind == "rules":
            long = t.startswith("long")
            terms = (
                ["single", "many", "invalid"]
                if long
                else ["correct", "wrong", "multiple", "other", "invalid", "cap"]
            )
            n = {
                **one_sizes,
                "add": 93,
                "longgsm": 242,
                "longsvamp": 54,
                "longtab": 203,
            }[t]
            for z in x["grade"].values():
                assert z[terms[0]].shape[1:] == (n, 2, 2, 2, 2)
                assert (sum(z[k] for k in terms) == 1).all()
            if not long:
                for z in x["prob"].values():
                    assert (z["one_token"] + z["bad_one_token"] <= 1 + 2 / 65535).all()
        elif kind == "replay":
            assert (x["masks"]["changed"] <= x["masks"]["fixed"]).all()
        else:
            raise ValueError(key)
        estimates = evaluate.summary(key, x, manifest, 0)
        assert estimates
        if not manifest["pilot"]:
            count = (
                1
                if kind in ("stock", "free")
                or m in ("gr8", "q314")
                or (kind == "word" and m == "qwen3")
                else 3
            )
            if kind == "draft":
                count = len(estimates["conflicts"]["C"]["fits"])
            assert count in (1, 3)
            for name, row in estimates.items():
                for field in row.values():
                    assert len(field["fits"]) == (2 if name == "lasttwo" else count)
    for m in ("o37", "qwen3"):
        for t in sizes:
            path = inputs[f"path-{m}-{t}"]
            trace = inputs[f"trace-{m}-{t}"]
            for a, b in (("hidden", "hidden"), ("s0", "solver_a"), ("s1", "solver_b")):
                assert np.array_equal(path["masks"][a], trace["masks"][b])
        for t in one_sizes:
            for k in ("initial", "words", "unique"):
                args = [
                    inputs[f"{regime}-{m}-{t}"]["masks"][k]
                    for regime in ("one", "ordinary", "paired")
                ]
                assert all(np.array_equal(v, args[0]) for v in args)
    assert evaluate.counts() == (BASE / "tallies.csv").read_bytes()
    print("Reconstructed", len(inputs), "sets of estimates.")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "--allow-pilot", action="store_true", help="Development archives only"
    )
    args = ap.parse_args()
    print("Checked", files(), "archive entries.")
    toy()
    check_comparison()
    check_extra()
    verified_answers.check_examples()
    score_checks(args.allow_pilot)
