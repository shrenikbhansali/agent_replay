"""Offline consistency checks for the blinded scores and the training example."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import evaluate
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


def score_checks(allow_pilot=False):
    manifest = json.loads((BASE / "panels_grade.json").read_text())
    assert allow_pilot or not manifest["pilot"]
    assert list(one_step.MODES) == manifest["prompts"]
    assert manifest["version"] == 2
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
        elif kind == "replay":
            assert (x["masks"]["changed"] <= x["masks"]["fixed"]).all()
        else:
            raise ValueError(key)
        estimates = evaluate.summary(key, x, manifest, 0)
        assert estimates
        if not manifest["pilot"]:
            count = 1 if kind == "stock" or m in ("gr8", "q314") else 3
            for row in estimates.values():
                for field in row.values():
                    assert len(field["fits"]) == count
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
    score_checks(args.allow_pilot)
