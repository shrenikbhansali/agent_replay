"""Extract existing secondary results. No new model outputs."""

from pathlib import Path
import json, hashlib

H = Path(__file__).resolve().parent
R = H.parents[1]
S = R / "results/v4"


def load(p):
    return json.loads(p.read_bytes())


q = load(S / "signed_advice/readout.json")
d = {}
for r in ["qwen3", "o37"]:
    for t in ["ms24", "o332"]:
        k = r + "-" + t
        p = R / f"runs/v4/signed_advice/{k}-development.json"
        src = load(p)
        assert (
            len(src["jobs"]["keep"])
            == len(src["jobs"]["permute"])
            == len(src["jobs"]["redraw"])
            == 5
        )
        for i in range(5):
            assert len({v[i]["initial"] for v in src["jobs"].values()}) == 1
        x = src["estimates"]
        d[k] = {
            name: {
                field: x[name][field]
                for field in ["pp", "both90", "by_seed", "family", "adjusted"]
            }
            for name in ["logged", "rate", "residual", "without"]
        }
        assert (
            abs(x["logged"]["pp"] - q["development"]["cells"][k]["observed"]) < 1.0e-5
        )
        assert abs(x["logged"]["pp"] - x["rate"]["pp"] - x["residual"]["pp"]) < 1.0e-6
        d[k]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        d[k]["transfer"] = {
            a: q["transfer"]["cells"][k][a] for a in ["observed", "adjusted"]
        }
    panels = load(S / f"judge_prose/results/{r}_3.json")["reported"]["panels"]
    d[r + "_prose"] = {
        t: dict(z["scores"]["values"]["C"], strict=z["strict"])
        for t, z in panels.items()
    }
    for t, z in panels.items():
        v = z["scores"]["values"]
        d[r + "_prose"][t]["error"] = v["E"]
        d[r + "_prose"][t]["gate_metrics"] = {
            k: v[k] for k in ("prose_C", "prose_E", "AB_verbose", "BA_verbose")
        }
        assert z["strict"] == (
            all(v[k]["joint"][0] > 0 for k in ("C", "E", "prose_C", "prose_E"))
            and min(v["C"]["fits"]) > 0
            and min(v[k]["mean"] for k in ("AB_verbose", "BA_verbose")) >= 90
        )
    for t in ("bird", "spider", "apps"):
        b = load(S / f"moving_boundary/{t}_{r}.json")
        d[t + "_" + r] = dict(
            shift=b["high_minus_low"],
            low=b["matched_differences"]["low"]["gap"],
            high=b["matched_differences"]["high"]["gap"],
        )
    rates = load(S / f"award/suggest-{r}-o332.json")["absolute_rates_pct"]["base"]
    d[r + "_base"] = {
        t: {x: y[x] for x in ["bad_wrong", "good_wrong", "bad_valid", "good_valid"]}
        for t, v in rates.items()
        for y in [v["hidden"]]
    }
(H / "supplement" / "secondary.json").write_text(
    json.dumps(d, sort_keys=True, indent=2) + "\n"
)
