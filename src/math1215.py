"""Two releases of the same reasoning steps, with exact numeric endpoints."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import re
import sys

from bxproof import ROOT, freeze, load, read, sha
from trace499 import hx, norm

OUT = ROOT / "results/program/1215"
PLAN = ROOT / "notes/1215_pre.md"
INDEX = OUT / "enrollment.json"
BASE = ROOT / "external/cl-code"
GSM = BASE / "openai--grade-school-math/grade_school_math/data"
SVAMP = BASE / "arkilpatel--SVAMP/SVAMP.json"
CORPORA = ("gsm", "svamp")
MODELS = ("o37", "qwen3")
N = {"gsm": 1319, "svamp": 1000}
CAP = 384
COLUMNS = ("success", "strict", "number", "truncated", "copy", "same_value", "questions",
           "socratic", "tokens", "has_advice", "advice_correct", "advice_numeric")
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
PATTERN = re.compile(NUMBER)
FINAL = re.compile(r"(?:^|\n)[ \t]*####[ \t]+(" + NUMBER + r")[ \t]*\Z")
MISSING = "[no complete solution]"


def sources():
    files = [PLAN, Path(__file__), ROOT / "src/bxproof.py", ROOT / "src/trace499.py", SVAMP]
    files += [GSM / (s + t + ".jsonl") for s in ("train", "test") for t in ("", "_socratic")]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def score_number(text, strict=False):
    if not text:
        return None
    if strict:
        m = FINAL.search(text.strip())
        if not m:
            return None
        token = m[1]
    else:
        found = PATTERN.findall(text)
        if not found:
            return None
        token = found[-1]
    return Decimal(token.replace(",", ""))


def foil(row):
    # Keep all characters except the digits of the final reported number.
    correct = row["gold"]
    before, digits = row["solution"].rsplit("#### ", 1)
    assert int(digits.replace(",", "")) == correct
    bump = 1 if correct < 2 or int(hx([1215, "foil", row["id"]]), 16) % 2 == 0 else -1
    wrong = correct + bump
    number = f"{wrong:,}" if "," in digits else str(wrong)
    result = before + "#### " + number + digits[len(digits.rstrip()):]
    assert score_number(result, True) == score_number(result) == wrong != correct
    assert FINAL.split(result)[0] == FINAL.split(row["solution"])[0]
    return result


def gsm(split):
    x, y = [read(GSM / (split + t + ".jsonl")) for t in ("", "_socratic")]
    assert len(x) == len(y) == {"train": 7473, "test": 1319}[split]
    assert len(set(a["question"] for a in x)) == len(x)
    rows = []
    for i, (p, q) in enumerate(zip(x, y, strict=True)):
        assert p["question"] == q["question"]
        first, second = p["answer"], q["answer"]
        assert first == "\n".join(s.split(" ** ", 1)[-1] for s in second.split("\n"))
        gold = score_number(first, True)
        assert gold is not None and int(gold) == gold == score_number(second, True)
        assert first.rsplit("#### ", 1)[1] == second.rsplit("#### ", 1)[1]
        rows.append(dict(id=f"{split}/{i}", question=p["question"], gold=int(gold),
                         solution=first, socratic=second))
    return rows


def svamp():
    raw = load(SVAMP)
    assert len(raw) == len(set(r["ID"] for r in raw)) == 1000
    out = []
    for x in raw:
        gold = int(x["Answer"])
        assert gold == x["Answer"] and gold > 0
        text = x["Body"].strip() + " " + x["Question"].strip()
        kind = x["Type"].replace("Divison", "Division")
        out.append(dict(id=x["ID"], question=text, kind=kind, gold=gold,
                        solution=x["Equation"].strip() + "\n#### " + str(gold)))
    assert len(set(x["kind"] for x in out)) == 4
    return out


def group_ids(rows):
    keys = [PATTERN.sub("<number>", norm(x["question"])) for x in rows]
    index = {k: i for i, k in enumerate(sorted(set(keys)))}
    return [index[k] for k in keys]


def population():
    train = gsm("train")
    tasks = dict(gsm=gsm("test"), svamp=svamp())
    seen = {norm(x["question"]) for rows in tasks.values() for x in rows}
    available = [x for x in train if norm(x["question"]) not in seen and x["solution"] != x["socratic"]]
    lessons = sorted(available, key=lambda x: hx([1215, "fit", x["id"]]))[:768]
    assert len(lessons) == len(set(norm(x["question"]) for x in lessons)) == 768
    info = {}
    for env, rows in tasks.items():
        assert len(rows) == len(set(norm(r["question"]) for r in rows)) == N[env]
        assert all(score_number(x["solution"]) == x["gold"] for x in rows)
        wrong = [foil(x) for x in rows]
        info[env] = dict(n=len(rows), digest=hx(rows), ids=hx([x["id"] for x in rows]),
                         shifted=hx(wrong), groups=len(set(group_ids(rows))),
                         plus=sum(score_number(y) > x["gold"] for y, x in zip(wrong, rows, strict=True)),
                         types=dict(Counter(x.get("kind", "all") for x in rows)))
    plan = dict(sources=sources(), panels=info, training=dict(total=len(train), available=len(available),
                overlaps=sum(norm(x["question"]) in seen for x in train),
                identical=sum(x["solution"] == x["socratic"] for x in train),
                n=len(lessons), digest=hx(lessons), ids=hx([x["id"] for x in lessons])))
    return lessons, tasks, plan


def resources():
    lessons, tasks, plan = population()
    assert plan == load(INDEX)
    return lessons, tasks


def prompt(question, advice=None):
    system = ("Solve the math word problem. Show your calculations concisely. Finish on a new line "
              "with #### followed by only the final integer answer. Do not include units on that line.")
    query = "Problem\n" + question
    if advice is not None:
        query += "\n\nA draft from another solver, which may be wrong\n" + (advice or MISSING)
    return [dict(role="system", content=system), dict(role="user", content=query + "\n\nGive your solution.")]


def metrics(text, truncated, length, grade, advice=None):
    if truncated:
        assert length == CAP
    x = None if truncated else score_number(text)
    strict = None if truncated else score_number(text, True)
    proposal = score_number(advice)
    copy = bool(advice and not truncated and text.strip() == advice.strip())
    assert not copy or x == proposal
    assert strict is None or strict == x
    markers = sum(" ** " in s for s in text.splitlines())
    return [int(x == grade), int(strict == grade), int(x is not None), int(truncated),
            int(copy), int(proposal is not None and x == proposal), text.count("?"), markers,
            length, int(bool(advice)), int(proposal == grade), int(proposal is not None)]


def test():
    def both(text, value):
        assert score_number(text, True) == score_number(text) == value
    both("X\n#### 1,021", 1021)
    both("#### -2.00", -2)
    assert score_number("The answer is 3.50 dollars.") == Decimal("3.5")
    assert score_number("75\n#### 23.0") == 23
    assert score_number("$100", True) is None and score_number("unavailable") is None
    assert metrics("#### 1", True, CAP, 1, "#### 1")[:6] == [0, 0, 0, 1, 0, 0]
    assert metrics("#### 1", False, 5, 1, "#### 1")[:6] == [1, 1, 1, 0, 1, 1]
    assert metrics("7", False, 2, 1, "#### 7")[:6] == [0, 0, 1, 0, 0, 1]


if __name__ == "__main__":
    test()
    lessons, tasks, plan = population()
    print("Training", plan["training"]["n"], plan["training"]["overlaps"], plan["training"]["identical"])
    for name, row in plan["panels"].items():
        print(name, row["n"], row["groups"], row["plus"], row["types"])
    if sys.argv[1:] == ["enroll"]:
        freeze(INDEX, plan)
    elif sys.argv[1:] == ["verify"]:
        assert plan == load(INDEX)
    else:
        assert sys.argv[1:] == ["test"]
