"""Build private claim-to-artifact index. Only relative, nonidentifying paths; do not bundle this index for review."""

from pathlib import Path
from hashlib import sha256
import json, csv, subprocess, re

H = Path(__file__).resolve().parent
R = H.parents[1]
snap = "54b2e19bd6092faa6b19738e233aca63d91f7bcd"
P = H / "supplement"
build = (
    subprocess.check_output(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "paper/eplus/recover.py",
            "paper/eplus/supplement",
            "paper/eplus/*.tex",
        ],
        cwd=R,
        text=True,
    ).strip()
    or "working tree"
)
dirs = {
    "H": "heading",
    "D": "token",
    "Q": "moving_boundary",
    "J": "award/endorsement",
    "S": "award/suggestion/fits",
    "M": "step_control",
    "T": "relay_channels/fits",
    "L": "wild",
    "R": "pass_length",
    "F": "judge_prose/fits",
}


def rel(p):
    return str(p.relative_to(R))


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


art = {}
ledger = {}
refs = {}


def register(p):
    assert p.is_file(), p
    if rel(p) not in art:
        art[rel(p)] = digest(p)
    return rel(p)


for key, sub in dirs.items():
    paths = sorted(
        (R / "runs/v4" / sub).glob(
            "**/complete.json"
            if key == "J"
            else "*/fit.json"
            if key == "M"
            else "*/complete.json"
        )
    )
    if key == "T":
        paths += sorted((R / "runs/v4/single_chain/fits").glob("*/complete.json"))
    for p in paths:
        z = load(p)
        name = p.parent.name
        if key == "H" and "Whole" not in name:
            continue
        if key == "D" and not re.search("_(next|fork|tail)[FL]_", name):
            continue
        if key == "J" and name != "gsm":
            continue
        if key == "L" and not re.search("_(Logged|Draw)_", name):
            continue
        if key == "S" and not ("o332" in name or "base" in name or "tie" in name):
            continue
        paths = [p] + [
            f
            for f in p.parent.iterdir()
            if f.name in ("grades.json", "solutions.json", "meta.json", "scores.npy")
            or f.suffix == ".gz"
        ]
        record = dict(
            source=z.get("head", z.get("commit", snap)),
            job=z.get("job"),
            files=[register(v) for v in sorted(paths)],
            config=z.get("config", {}),
            initial=z.get("train", {}).get("initial")
            if isinstance(z.get("train"), dict)
            else None,
        )
        ledger.setdefault(key, []).append(record)
        if key in ["H", "D", "Q"]:
            k = re.sub(r"(Whole|fork|next|tail)[FL]_", r"\1_", name)
            if key == "Q":
                k = re.sub(r"_[FL](high|low)_", r"_\1_", k)
            train = z["train"]
            identity = (
                train["initial"],
                len(train["losses"]),
                train["contract"]["total_answers" if key == "D" else "answers"],
                train["contract"]["marginals" if key == "H" else "schedule"],
            )
            assert refs.setdefault(k, identity) == identity, k
for f in sorted((H / "evidence").glob("*.json")):
    if f.name in ["training_receipts.json", "evidence_hashes.json"]:
        continue
    z = load(f)
    assert z["out"] == digest(P / (f.stem + ".npz"))
    assert z["program"] == digest(H / "recover.py")
    if "heading" in f.stem:
        for k, v in z["raw"].items():
            for field, path in [
                ("receipt", "complete.json"),
                ("grades", "grades.json"),
            ]:
                assert v[field] == art["runs/v4/heading/" + k + "/" + path]
    if "advice" in f.stem:
        for k, v in z["raw"].items():
            assert v["archive"] in art.values() and v["receipt"] in art.values()
print("receipts", {k: len(v) for k, v in ledger.items()})
(H / "evidence/training_receipts.json").write_text(
    json.dumps(ledger, sort_keys=True, indent=1) + "\n"
)
rows = []
aux = (H / "build/review/review.aux").read_text()


def label(k):
    m = re.search(r"\\newlabel\{" + re.escape(k) + r"\}\{\{([^}]*)\}\{(\d+)\}", aux)
    assert m, k
    return "p" + m[2] + " " + k + " " + m[1]


model = "Qwen3-8B, OLMo 3 7B Instruct"
program = "BIRD train 520 to BIRD dev 460/1534, Spider dev 305/1034; LCB lite 216 to APPS train Codewars 192/800"
unit = "957 conflicts x 2 readers x 3 seeds = 5742 paired observations"
protocol = "SQLite snapshot BIRD set, Spider result evaluator, APPS tests twice"
math = "GSM8K train singles 1773 to GSM8K test 247, SVAMP 181, TabMWP numeric dev 496"
mtest = "924 of 8029; four displays/condition, equal task means; five paired fits"
grade = "exact rational calculations; terminated numeric lines, last number; wrong trace checks every line"


def add(
    code,
    claim,
    page,
    exp,
    paths,
    scripts,
    models,
    seeds,
    split,
    verifier,
    decode,
    den,
    ci,
    status,
    caveat,
):
    fs = []
    for pat in paths.split():
        hit = sorted(R.glob(pat))
        assert hit, pat
        fs.extend(register(f) for f in hit)
    if code in dirs:
        fs.append(register(H / "evidence/training_receipts.json"))
    prog = []
    for s in scripts.split():
        p = R / ("src/v4/" + s + ".py" if "/" not in s else s)
        prog.append(register(p))
    rows.append(
        [
            code,
            claim,
            " / ".join(label(t) if ":" in t else t for t in page.split("|")),
            exp,
            "|".join(fs),
            "|".join(art[f] for f in fs),
            "|".join(prog),
            snap,
            build,
            models,
            seeds,
            split,
            verifier,
            decode,
            den,
            ci,
            status,
            caveat,
        ]
    )


p = "paper/eplus/supplement/"
add(
    "H",
    "Heading counts and conditional choice; C; 2106/0; SQL 1998, Python 108; strict 1764+90; BIRD cell rates",
    "tab:heading",
    "v4_heading whole",
    p
    + "heading_*.npz paper/eplus/evidence/heading_*.json results/v4/heading/*whole_3s.json",
    "heading_counts heading_run report_heading prereg/v4_heading.md paper/eplus/recover.py",
    model,
    "155101-3",
    program,
    protocol,
    "greedy, free and two forced headings, both orders",
    unit,
    "descriptive conjunctions and rates; separate fits in appendix",
    "planned intervention, joint and strict counts descriptive",
    "8 forced grades vs 12 copies with free agreement; shared SQL fits",
)
add(
    "H2",
    "Free accuracy and cross-seed null 0/22968, G and exact-copy decomposition, residual below 3.49 points",
    "tab:within|tab:parts",
    "v4_heading whole",
    p
    + "heading_*.npz paper/eplus/evidence/heading_*.json paper/eplus/evidence/training_receipts.json",
    "heading_counts report_heading paper/eplus/supplement/exhibits.py paper/eplus/recover.py",
    model,
    "155101-3",
    program,
    protocol,
    "greedy both displays",
    unit
    + " for C, six ordered seed pairs per history per reader per question for null",
    "descriptive accounting identity",
    "new post hoc comparison after blind review",
    "pairs share fits and questions; failure partition is not mediation",
)
add(
    "Q",
    "Conditional signs, all-seed miss, no matched-odds equivalence",
    "tab:move|tab:matchedtests",
    "v4_moving_boundary",
    p
    + "summaries.json paper/eplus/supplement/secondary.json results/v4/moving_boundary/*_*.json results/v4/prefix_link/*3s_grid.json",
    "moving_boundary boundary_report prereg/v4_moving_boundary.md",
    model,
    "153301-5",
    program,
    protocol,
    "greedy",
    "6 panel means over 5 paired fits; same 957 questions",
    "10000 paired seed x db/question percentile, .05/6; 90% TOST-style ±5 pp",
    "new q specified after exploratory rho on reused evaluation",
    "q changes amount, mean signs pass, APPS OLMo -5.73; no precise magnitude law",
)
add(
    "D",
    "First 1034, distinct 456, exact 998, Next 2 and Later 8",
    "tab:tokens",
    "v4_token_credit",
    p + "token_*.npz results/v4/token/events/*.json",
    "token_design token_credit branch_events prereg/v4_token_credit.md",
    model,
    "142701-3",
    program,
    protocol,
    "greedy solo and both orders",
    unit,
    "counts only",
    "planned weight comparison, retrospective event counts",
    "two solo passes required; no pooling with heading",
)
add(
    "M",
    "Update-matched advantage unestablished",
    "app:controls",
    "v4_step_control",
    "results/v4/step_control/*_full_3.json",
    "step_control step_opt prereg/v4_step_control.md",
    model,
    "142701-3 program; 174001-3 math",
    program + "; " + math,
    protocol + "; " + grade,
    "greedy",
    "two matching methods x six panels per domain",
    "original coupled-fit adjusted criteria",
    "prospective on seen problems",
    "shrinking contrast loses dose",
)
add(
    "J",
    "Teacher rates a, b, a/(a+b); eligibility",
    "tab:teachers",
    "v4_endorsement",
    "results/v4/award/endorsement.json results/v4/award/suggest-gate-*.json "
    + p
    + "summaries.json",
    "endorsement endorsement_stats suggestion_gate prereg/v4_endorsement.md prereg/v4_suggestion.md",
    "Mistral Small 24B 2501, OLMo 3.1 32B",
    "complete factorial",
    math,
    "correct letter by exact rational final",
    "next-token A/B logits",
    "1773 x 4 displays x 2 suggestions per teacher, separate no cue",
    "question bootstrap, adjusted teacher comparison",
    "planned screen",
    "only OLMo meets positive criterion; tokenizer and exact interface matter",
)
for code, claim, labelid, ci, status in [
    (
        "S",
        "Absolute rates, S, Keep-Redraw and Keep-Remove, format, trace, paraphrase and exposure",
        "tab:arms",
        "10000 paired task-stratified seed/question draws .05/6, separate sources 95%",
        "primary K-R planned; removal and ancillary descriptive",
    ),
    (
        "U",
        "Accuracy trade-off, even mix, corrections, introductions and between-Keep disagreements, fair 768, fixed proposer",
        "fig:utility",
        "new descriptive 95% paired bootstrap as in S; paired transitions from saved original records",
        "secondary and post hoc",
    ),
]:
    add(
        code,
        claim,
        labelid,
        "v4_suggestion o332",
        p
        + "advice_*.npz paper/eplus/evidence/advice_*.json results/v4/award/suggest-*-o332.json paper/correct/paired.json paper/eplus/supplement/displays_*.npz",
        "suggestion_data suggestion_run suggestion_report suggestion_stats paper/correct/paired.py paper/eplus/turnover.py paper/eplus/supplement/transitions.py paper/eplus/recover.py prereg/v4_suggestion.md",
        model + "; OLMo teacher",
        "270101-5",
        math,
        grade,
        "greedy 96",
        mtest + "; broader 3 x 256 sample may overlap",
        ci,
        status,
        "hold retained population fixed; reliability changes; S not all errors; near zero not equivalence",
    )
add(
    "N",
    "Five new fits per arm, rate permutation decomposition, transfer gate miss",
    "tab:rate",
    "v4_signed_advice",
    p
    + "secondary.json runs/v4/signed_advice/*-o332-development.json runs/v4/signed_advice/*-ms24-development.json results/v4/signed_advice/readout.json",
    "signed_advice signed_report signed_summary prereg/v4_signed_advice.md paper/eplus/secondary.py",
    model + "; both teachers",
    "270201-5 dev; 270201-20 transfer",
    math + "; 26 of 10529 transfer, 3 strata",
    grade,
    "greedy 96",
    mtest + "; 20 paired transfer seeds",
    "paired 90% residual ±4; transfer 98.75%",
    "separate follow-up, reused dev; transfer failed minimum",
    "Fair exactly half; never pool with Redraw, tiny transfer inconclusive",
)
add(
    "T",
    "T 28.5 to 4.4, placement extremes, 1.3 and 18 signs",
    "app:relay",
    "v4_relay_channels",
    p
    + "chain/*.npz results/v4/relay_channels/channels.json paper/calculation/channels.zip",
    "single_chain relay_channels paper/relay/estimates.py prereg/v4_single_chain.md prereg/v4_relay_channels.md",
    model + " cross-family; selected Mistral judge",
    "199001-3,200001-3",
    "3904 then 1804 opportunities; same 924 arithmetic conflicts",
    grade,
    "greedy; only complete passing trace accepted",
    "2 teaching directions x 3 tasks x 3 fit pairs",
    "descriptive means, abs before aggregation; signed count secondary",
    "selected judge, planned transitions",
    "different populations between letterings; decomposition gate not universal",
)
add(
    "L",
    "753 ties among 2048, 57.1 vs 40.1; single-label and broader order test",
    "sec:scope",
    "v4_wild and pass_order",
    "results/v4/wild/sample.json results/v4/wild/*effect_3s.json results/v4/public_order/*_3.json results/v4/gs/release.json",
    "wild_bank wild_data report_wild public_order prereg/v4_wild.md prereg/v4_pass_order.md",
    model,
    "162101-3",
    "GenSelect 2048 training, 640 unique success",
    "parsed boxed key match",
    "greedy reconstruction",
    "lists, multiple lists per stem possible",
    "descriptive skew, paired source tests",
    "screened release, planned order comparison",
    "released teacher successes only; not native judge training; single-label signs vary",
)
add(
    "R",
    "690 moved targets and placement cost on long lists",
    "sec:scope",
    "v4_pass_length",
    "results/v4/pass_length/*_3.json results/v4/pass_length/inventory.json results/v4/public_order/inventory.json",
    "pass_length pass_length_report prereg/v4_pass_length.md",
    model,
    "197001-3",
    "GenSelect 2048 to 256 new lists",
    "parsed boxed key match",
    "greedy reconstruction",
    "256 x 3 fits, extreme placements",
    "paired source test; accuracy cost descriptive",
    "follow-up after length pattern",
    "length distance content change together",
)
add(
    "F",
    "Free explanations 2/6",
    "tab:travel",
    "v4_letter_explanations",
    "results/v4/judge_prose/results/*_3.json " + p + "secondary.json",
    "judge_prose judge_prose_report prereg/v4_letter_explanations.md",
    model + "; Mistral judge",
    "195001-3",
    "362 swaps + 102 unchanged pairs + 384 singles, 924 conflicts",
    "final terminated numeric box",
    "greedy 512",
    "6 panels, 3 paired seeds",
    "30000 paired draws family 6 per endpoint",
    "selected judge follow-up",
    "task and training change",
)
add(
    "B",
    "Unadapted valid rates, opposing cue and sensitivity",
    "app:teacher",
    "v4_suggestion tie and base",
    "results/v4/award/suggest-*-tie.json results/v4/award/suggest-*-o332.json",
    "suggestion_data suggestion_stats prereg/v4_suggestion.md",
    model,
    "270101-5; base once",
    "GSM8K train, 924 conflicts",
    grade,
    "greedy 96",
    mtest,
    "descriptive",
    "stronger reversal fails",
    "format and teaching change between unadapted and Remove",
)
add(
    "I",
    "Full-workload interaction original parser",
    "app:relay",
    "calculation record replacement",
    "paper/calculation/tables/replace*.tex paper/calculation/tables/parsers.tex results/v4/path_values/*.json",
    "paper/calculation/exhibits.py paper/calculation/audit.py",
    model + "; Mistral as replacement",
    "174001-174003, see path_values reports",
    "GSM8K test, SVAMP, numeric TabMWP",
    grade,
    "greedy original interface",
    "8029 full questions, 6 panels",
    "archived intervals, no new fit",
    "historical boundary",
    "different parser changes rankings",
)
for name in ["supplement/exhibits.py", "secondary.py", "recover.py", "anchors.json"]:
    register(H / name)
(H / "evidence/evidence_hashes.json").write_text(
    json.dumps(art, indent=2, sort_keys=True) + "\n"
)
with (H / "evidence_manifest.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "claim_id,claim,pdf,canonical_experiment,paths,sha256,script_and_config,recovery_commit,eplus_sources,models,seeds,split,verifier,decoding,unit_and_denominator,interval,status,caveat".split(
            ","
        )
    )
    w.writerows(rows)
