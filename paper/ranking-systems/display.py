"""Generate manuscript tables from the promoted reports and record their numeric cells."""
from pathlib import Path
import hashlib
import json
from math import isclose

THIS = Path(__file__).resolve().parent
ROOT = THIS.parents[1]
SRC = ROOT/"rank2/evidence"
BUILD = THIS/"build"
BUILD.mkdir(exist_ok=True)
pins = {}
records = {}


def load(name, folder=SRC):
    p = folder/(name+".json")
    raw = p.read_bytes()
    pins[str(p.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def table(name, heads, rows, rules=(), decimals=2, stretch=False):
    begin = r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" if stretch else r"\begin{tabular}{@{}l"
    out = [begin+"r"*(len(heads)-1)+"@{}}", r"\toprule", " & ".join(heads)+r"\\", r"\midrule"]
    items = []
    for i, (key, label, values) in enumerate(rows):
        if i in rules:
            out.append(r"\midrule")
        cells = [v if isinstance(v, str) else f"{v:.{decimals}f}" for v in values]
        items.append([key, cells])
        out.append(label+" & "+" & ".join("$"+v+"$" for v in cells)+r"\\")
    out += [r"\bottomrule", r"\end{tabular*}" if stretch else r"\end{tabular}"]
    (BUILD/(name+".tex")).write_text("\n".join(out)+"\n")
    records[name] = items


def run():
    ex = load("expansion_assessment")
    prior = load("rank2_expansion_forecast", ROOT/"prereg")
    q = load("helm_assessment")
    agree = load("helm_agree")
    assert agree["assessment"] == pins["rank2/evidence/helm_assessment.json"]
    assert agree["checked"] == 451 and agree["largest"] < 1.e-9
    assert q["tests"] == dict(screening=True, wins=False, information=False, reversal=False, relevance=False)
    assert q["assessment"]["groups"] == 660
    labels = dict(bbh="BBH", korbench="KOR", finqa="FinQA", medqa="MedQA", kandk="K\\&K",
                  mean="Mean", humaneval="HumanEval", mbpp="MBPP")
    def ex_row(k):
        p = ex["summary"]["five"] if k == "mean" else ex["panels"][k]
        v = p["statistics"]
        h, s, a = [v[key]["estimate"] for key in "HSA"]
        assert isclose(s-a, v["S-A"]["estimate"], abs_tol=1.e-10)
        pred = -p["forecast"]["CV"]["estimate"][0]
        return k, labels[k], [h, s, a, pred, a-s]
    table("expand", ["Task", "$H$", "$S$", "$A$", "Pred.", "Obs."],
          [ex_row(k) for k in labels], (5, 6), stretch=True)
    sizes = []
    for k in labels:
        if k == "mean":
            continue
        p = ex["panels"][k]
        assert p["locked_forecast"] == prior["forecast"][k]
        st = p["statistics"]
        sizes.append((k, labels[k], [str(n) for n in p["locked_forecast"]["counts"]]+
                      [st[key]["estimate"] for key in ("Random4", "Oracle/S", "Oracle/A", "PairOffset/A")]))
    table("sizes", ["Task", "Hist.", "Eval.", "Rnd.", "$C_4$", "$C_{20}$", "Adj."], sizes, (5,), 1, True)
    fields = {"l1": "Llama 1B", "q17": "Qwen 1.7B", "q4": "Qwen 4B", "tulu": "Tulu 8B",
              "ms24": "Mistral 24B", "o332": "Olmo 32B", "q314": "Qwen 14B",
              "direct": "Direct mean", "direct_offset": "Adjusted", "direct_uniform": "Tie lottery",
              "plurality": "Vote"}
    stat = q["metrics"]["quasi_exact_match"]["all"]
    rows = []
    for tag, label in fields.items():
        def get(arm, choice):
            return stat[arm+"/"+tag+"/"+choice]["point"]
        rows.append((tag, label, [get(k, "D") for k in ("cq", "ce", "cw", "oq", "oe")]))
    table("direct", ["Judge", "$CQ$", "$CE$", "$CW$", "$OQ$", "$OE$"], rows, (4, 7), stretch=True)
    stats = []
    for metric, name in [("quasi_exact_match", "Quasi-exact"), ("exact_match", "Exact"), ("f1_score", "$F_1$")]:
        panel = q["metrics"][metric]
        stats.append((metric, name, [panel["primary"][k]["point"] for k in
                                    ("rm_S-A", "rm_S-H", "lm_interaction", "lm_D_E", "lm_D_E-W")]))
    table("grades", ["Grade", "$S-A$", "$S-H$", "$I$", "$D_E$", "$I_W$"], stats, stretch=True)
    screen = load("screen_assessment")
    alt = load("check_screen")
    assert alt["assessment"] == pins["rank2/evidence/screen_assessment.json"]
    assert alt["numeric_checks"] == 3310 and alt["maximum_absolute_error"] < 1.e-9
    assert not any(screen["tests"].values())
    rows = []
    for key, label in [("utility", "Triple utility"), ("pair", "Pair utility"),
                       ("weighted", "Weighted PDP"), ("occurrence", "Occurrence PDP"), ("pdp", "Segment PDP"),
                       ("priority", "Generator priority"), ("adjusted", "Adjusted PDP judge")]:
        t = screen["full"]["U3/"+key]
        rows.append((key, label, [t[k] for k in ("point", "lower", "upper")]))
    table("screen", ["Selection rule", "Quality", "Lower", "Upper"], rows, (5,), stretch=True)
    (BUILD/"verification.json").write_text(json.dumps(dict(pins=pins, rows=records), indent=2)+"\n")
    print("Tables", {k: len(v) for k, v in records.items()})


if __name__ == "__main__":
    run()
