"""Check true, wrong and counterfactual grades using deterministic arithmetic."""

import numpy as np
from . import calc_probe as c, calc_check as audit, calc_report as report


def data(side):
    q = "An artificial check."
    s = "((8+7)*9)+2"
    t = "((4+6)*9)+1"
    x, y = c.expr.parse(s), c.expr.parse(t)
    z = c.change(q, s, t, x, y, 0)
    assert z and z[1].final == 92 and z[1].steps[0] == 10
    row = dict(correct=(s, x), bad=(t, y), k=0, edited=z, q=q, gold=x.final)
    answers = {}
    trials = {}
    for key, prompt, pre, full in c.views(0, row):
        _, a, k, kind = key.split(".")
        if pre:
            assert full.startswith(pre)
            text = full[len(pre) :]
        else:
            p = x if int(a) == side else y if int(k) == 0 else z[1]
            text = c.p.render(c.p.trace(p))
        answers[key] = dict(raw=text, ended=True)
        if key.endswith(".0.free"):
            trials[key] = [answers[key]] * 8
    a = audit.assess(0, row, answers, trials)
    b = {k: np.full((1, 3), float(v)) for k, v in a.items()}
    for k in a:
        if k.startswith("greedy_"):
            b[k.replace("greedy_", "original_")] = b[k]
    return b


def test_joint():
    d = dict(zip(c.ARMS, [data(0), data(1)]))
    q = report.analyze(d, 7171)
    assert all(q["tests"].values())
    vals = q["operand"]["values"]
    for k in [
        "all_values",
        "all_traces",
        "draw_value",
        "draw_aligned",
        "joint_aligned",
        "joint_wrong",
        "joint_value",
        "switch",
    ]:
        assert vals[k]["mean"] == 100, k
    for k in [
        "reverse",
        "draw_mirror",
        "joint_mirror",
        "valid_C_error",
        "invalid_C_value",
    ]:
        assert vals[k]["mean"] == 0, k
    q = report.analyze(dict(zip(c.ARMS, [data(1), data(0)])), 7171)
    assert q["tests"] == dict(retained=False, control=True, consequent=True, free=False)


if __name__ == "__main__":
    test_joint()
    print("verified")
