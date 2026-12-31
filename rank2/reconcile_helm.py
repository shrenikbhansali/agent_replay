"""Compare estimates reconstructed by two readers after the frozen reports are available."""
import json
import os
from pathlib import Path

from rank2.acquire import ROOT, sha
from rank2.decision import save

LOCK = ROOT/"prereg/rank2_helm_forecast.json"
EVIDENCE = ROOT/"rank2/evidence"
MAIN = EVIDENCE/"helm_assessment.json"
AUDIT = EVIDENCE/"helm_independent.json"


def reconcile(lock, main, alt):
    rows = {}
    def number(key, a, b):
        assert key not in rows
        error = abs(a-b)
        assert error < 1.e-9, (key, error)
        rows[key] = error
    def interval(prefix, a, b):
        assert set(a) == set(b) == {"point", "lower", "upper"}
        for k in a:
            number(prefix+"/"+k, a[k], b[k])
    assert main["seed"] == alt["seed"] and main["draws"] == alt["draws"] == 16384
    assert not alt["descriptive_only"]
    for key, group in alt["history"].items():
        fit = lock["selection"][key]
        assert group["order"] == fit["order"] and group["P"] == fit["rm"]["P"]
        assert set(group["pair"]) == set(fit["rm"]["tags"])
        for j, tag in enumerate(fit["rm"]["tags"]):
            for metric, target in [("accuracy", "agreement"), ("threshold", "threshold")]:
                number(key+"/"+tag+"/"+metric, group["pair"][tag][metric], fit["rm"][target][j])
    obs = main["metrics"]["quasi_exact_match"]
    for k, cells in alt["cells"].items():
        for t, values in cells.items():
            method = t if t != "P" else "rm_P"
            for label, v in values.items():
                key = k+"/"+method+"/"+label
                interval(key, v, obs["all"][key])
    for k, key in [("P_S-A", "rm_S-A"), ("P_S-H", "rm_S-H"), ("D_E-D_Q", "lm_interaction"),
                   ("D_E", "lm_D_E"), ("D_E-D_W", "lm_D_E-W")]:
        interval(k, alt["primary"][k], obs["primary"][key])
    for k, key in [("D_Q", "cq/direct/D"), ("D_W", "cw/direct/D")]:
        interval(k, alt["primary"][k], obs["all"][key])
    flipped = obs["primary"]["lm_minus_D_Q"]
    interval("-D_Q", alt["primary"]["D_Q"],
             dict(point=-flipped["point"], lower=-flipped["upper"], upper=-flipped["lower"]))
    s = obs["subsets"]["linked"]["estimates"]
    interval("linked_w", alt["donor_linked"]["D_W"], s["direct_cw_D"])
    interval("linked_ew", alt["donor_linked"]["D_E-D_W"], s["lm_D_E-W"])
    return dict(checked=len(rows), largest=max(rows.values()),
                at=max(rows, key=rows.get), history_winners={k: s["P"] for k, s in alt["history"].items()})


def main():
    assert __debug__
    lock, report, alt = [json.loads(path.read_bytes()) for path in (LOCK, MAIN, AUDIT)]
    assert alt["forecast"] == report["forecast"] == sha(LOCK)
    assert alt["assessment"] == sha(MAIN)
    assert alt["code"] == sha(ROOT/"rank2/helm_independent.py")
    result = reconcile(lock, report, alt)
    z = dict(job=os.environ["SLURM_JOB_ID"], forecast=sha(LOCK), assessment=sha(MAIN),
             audit=sha(AUDIT), **result)
    save(Path(os.environ["RANK_PRIVATE"])/"helm_agree.json", z)
    print("PASS", result)


if __name__ == "__main__":
    main()
