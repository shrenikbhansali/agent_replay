"""Audit table extraction and reported quantities against source artifacts."""
import hashlib
import json
import re
from pathlib import Path

from display import run, BUILD, SRC, ROOT


def get(name):
    return json.loads((SRC/(name+".json")).read_bytes())


def compact(value):
    return " ".join(value.replace(",", "").replace("−", "-").split())


def main():
    assert __debug__
    payload = (BUILD/"verification.json").read_bytes()
    run()
    assert payload == (BUILD/"verification.json").read_bytes()
    record = json.loads(payload)
    for name, digest in record["pins"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    pages = (BUILD/"main.txt").read_text().split("\f")
    text = compact(" ".join(pages))
    assert len(pages) > 9 and "Conclusion" in compact(" ".join(pages[:8]))
    assert "Anonymous ACL submission" in text and "??" not in text
    tables = {}
    for key, rows in record["rows"].items():
        for label, cells in rows:
            expected = compact(" ".join(cells))
            assert expected in text, (key, label, expected)
        tables[key] = len(rows)

    checks = []
    text = compact(" ".join(t for t in (BUILD/"raw.txt").read_text().splitlines() if not t.isdigit()))
    def exact(x, places=2):
        value = f"{x:.{places}f}"
        assert value in text, value
        checks.append(value)
    def bounds(r, sign=1):
        if "point" in r:
            point, lo, hi = (r[k] for k in ("point", "lower", "upper"))
        else:
            point = r["estimate"]
            lo, hi = r["ci"]
        exact(sign*point)
        if sign < 0:
            lo, hi = -hi, -lo
        assert compact(f"[{lo:.2f} {hi:.2f}]") in text or f"[{lo:.2f}{hi:.2f}]" in text, (lo, hi)
        checks.extend([lo, hi])

    panels = get("expansion_assessment")
    assert max(get("expansion_replay")["maximum_errors"].values()) < 1.e-9
    e = panels["summary"]["five"]
    st = e["statistics"]
    for key in ("H", "Random4", "WithH4", "Oracle/S", "Oracle/A", "PairOffset/A"):
        exact(st[key]["estimate"])
    bounds(st["S-A"])
    bounds(st["S-H"], -1)
    bounds(st["PairOffset/S-A"])
    bounds(panels["summary"]["three"]["statistics"]["S-A"])
    for k in ("S-A", "S-H"):
        exact(st[k]["low05"])
    for k in ("Training", "CV"):
        exact(e["forecast"][k]["absolute"][0])
    b = get("balanced")["summary"]["five"]
    bounds(b["gain_uniform"])
    bounds(b["hist4-uniform"])
    assert abs(b["hist4-uniform"]["estimate"] - b["gain_uniform"]["estimate"] - st["S-A"]["estimate"]) < 1.e-8
    p = [panels["panels"][k]["profiles"] for k in ("bbh","korbench","finqa","medqa","kandk")]
    for i in range(4):
        assert sum(v["Raw"+str(i)]["value"][-1]-v["Raw"+str(i)]["value"][3] for v in p) < 0
    exact(20*sum(v["best_raw"][-1] for v in p))
    def event(k):
        return 20*sum(v["Pair"]["events"][k] for v in p)
    for k in ("switch", "points_gained", "points_lost", "headroom", "found"):
        exact(event(k))
    exact(event("points_gained")-event("found"))
    for sel in ("disputed", "signature_or_dispute"):
        for val in get("parser_stress")["five"]["S-A"]["bounds"][sel].values():
            exact(val)
    bounds(get("round_primary")["summary"]["main"]["match-crossed"])
    risk = get("round_risk_primary")["summary"]["main"]
    assert risk["count_different_judges"] == 29
    exact(-risk["hindsight"]["matched_minus_best_single"])
    for k in ("system_change", "grade_change", "gain", "loss"):
        exact(risk["matched"]["equal"]["matched-crossed"][k]["estimate"])
    for k in ("reusable","per_item","prompt"):
        for measure in ("changed","assessment_cost"):
            exact(risk["risk"][k]["draws"][measure]["mean"])
    for contrast in get("screen_assessment")["primary"].values():
        bounds(contrast)

    q = get("helm_assessment")
    main = q["metrics"]["quasi_exact_match"]
    for k in ("rm_S-A", "rm_S-H", "lm_interaction", "lm_D_E"):
        bounds(main["primary"][k])
    bounds(main["subsets"]["linked"]["estimates"]["lm_D_E-W"])
    bounds(main["subsets"]["fit"]["estimates"]["lm_interaction"])
    assert main["subsets"]["fit"]["n"] == 657
    for k in ("lm_interaction", "lm_D_E"):
        bounds(q["refit"]["effects"][k])
    bounds(main["all"]["ce/containment/D"])
    bounds(main["all"]["cq/direct_offset/D"], -1)
    bounds(main["all"]["ce/direct_offset/D"])
    exact(main["all"]["ce/direct_offset/A"]["point"])
    for tag in ("ms24","o332","q314"):
        counts = get("helm_enc_"+tag)["cells"]
        assert counts["ce"]["distinct"] == counts["cq"]["distinct"] == 14441
        assert counts["cq"]["clipped"] == 0 and 217 <= counts["ce"]["clipped"] <= 279
    for k in ("ce/containment/A", "ce/direct/A", "cw/direct/D", "oe/direct/D",
              "oe/supported_plurality/S", "oe/supported_plurality/A"):
        exact(main["all"][k]["point"])
    lex = q["lexical"]["all"]["estimates"]
    bounds(lex["direct_e_a_minus_supported_q"])
    for k in ("direct_supported_q_a", "direct_a_e_minus_q", "direct_s_e_minus_q"):
        exact(lex[k]["point"])
    for j in ("q314", "ms24", "o332"):
        assert main["all"]["ce/"+j+"/D"]["point"] > main["all"]["cq/"+j+"/D"]["point"]
    for delta in ("0.0", "0.125", "0.25"):
        exact(get("nq_sensitivity")["ranges"][delta]["ce-cq_lo"]["point"])

    g = get("ground_assessment")
    audit = get("check_ground")
    assert audit["assessment"] == hashlib.sha256((SRC/"ground_assessment.json").read_bytes()).hexdigest()
    assert audit["maximum_absolute_error"] < 1.e-9 and audit["checked_numeric_entries"] == 2278
    st = g["main"]["primary"]["stats"]
    for k in ("q_D", "e_D"):
        bounds(st["direct/"+k], -1)
        assert abs(st["direct_offset/"+k]["point"]) < .06
    for k in ("e_A","e_H"):
        exact(st["direct/"+k]["point"])
    for k in ("ms24","q314","o332"):
        assert st[k+"/e-q_D"]["point"] > 0
    for panel in (g["main"]["primary"], g["main"]["subsets"]["no_accepted_abstention"],
                  g["full_official"]["results"]["primary"]):
        bounds(panel["stats"]["direct/e-q_D"])
    for v in g["main"]["variants"].values():
        exact(v["stats"]["direct/e-q_D"]["point"])
    assert g["main"]["audit"]["rows_accepted_abstention"] == 44
    assert g["main"]["audit"]["counts"]["accepted_abstention"] == 72
    print("PASS", tables, sum(tables.values()), "rows and", len(checks), "prose spot checks")
    print("PDF", hashlib.sha256((BUILD/"main.pdf").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
