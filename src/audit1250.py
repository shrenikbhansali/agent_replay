"""Private text audit for last-number grades after the one-word prompt intervention."""
import os
from pathlib import Path
import re
import sys
from decimal import Decimal

from bxproof import ROOT, freeze, load, sha
import front1246 as w
import numeric1250 as stats
from front1246 import arithmetic as ar, a, l, hx

PLAN = ROOT/"notes/1250_pre.md"
OUT = stats.OUT
TAIL = re.compile(r"""[\s.!?'"\])}*$~_\x60\\]*\Z""")
ANSWER_TAG = re.compile(r"""(?ix)
    (?:\#{4}|\\boxed\s*\{|\b(?:final\s+)?answer\s*(?:is\b|=|:))
    [\s*\x60$_{}\\()]*\Z""")
BAD_PREFIX = re.compile(r"""(?:[\w/÷^.]|[eE][-+]|\b\\frac\s*\{[^}]*\}\s*\{)\s*\Z""")


def novel(task):
    q = task["question"]
    return int(all(abs(Decimal(z.replace(",", ""))) != abs(task["gold"])
                   for seq in (q, q.replace(",", "")) for z in ar.m.PATTERN.findall(seq)))


def flags(task, y, stopped, start=False):
    q = task["question"].strip()
    user = ar.m.prompt(task["question"])[1]["content"]
    whole = (w.PREFIX if start else "")+y
    echo = any(z.strip() in {q, user.strip(), user.removeprefix("Problem\n").strip()} for z in (whole, y))
    contains = q in whole
    raw = ar.m.score_number(y) if stopped else None
    strict = ar.m.score_number(y, True) if stopped else None
    score = raw == task["gold"]
    assert strict is None or strict == raw
    nums = list(ar.m.PATTERN.finditer(y))
    calc = "=" in y and len(nums) >= 2
    line = (y.strip().splitlines() or [""])[-1]
    last = list(ar.m.PATTERN.finditer(line))
    terminal = explicit = False
    if last and score and not echo:
        m = last[-1]
        before, after = line[:m.start()], line[m.end():]
        assert Decimal(m.group().replace(",", "")) == raw
        terminal = bool(TAIL.fullmatch(after) and not BAD_PREFIX.search(before.rstrip(" \t"))
                        and not before.endswith(("+", "-")))
        # A separator after an ordinary word is allowed. Adjacency to a variable is not.
        if before.endswith((" ", "\t")) and not re.search(r"[/÷^]\s*$", before):
            terminal = bool(TAIL.fullmatch(after))
        explicit = bool(strict == raw or (ANSWER_TAG.search(before) and TAIL.fullmatch(after)))
    return list(map(int, (score, strict == task["gold"], not stopped, echo, contains, calc, terminal,
                          explicit, terminal or explicit, score and not echo, strict is not None)))


def collect(version):
    f = w.OUT/(version+".json")
    record = load(f)
    source = ROOT/record["anchor"]
    assert sha(source) == record["sources"][record["anchor"]]
    old = load(source)
    keys = {k: old["columns"].index(k) for k in ("success", "strict", "limit", "echo")}
    members = {(r["model"], r["role"], r["seed"] if r["role"] != "base" else stats.SEEDS[0]): (j, r)
               for j, r in old["runs"].items() if r["role"] in ("base", "equal")}
    tasks = ar.m.resources()[1]
    fixed = {env: [novel(row) for row in rows] for env, rows in tasks.items()}
    info, allruns, cached = {}, {}, {}
    for job, row in record["runs"].items():
        model, _, role = row["args"]
        seed = row["seed"]
        anchor, previous = members[model, role, seed]
        node0 = (ar.OUT if role == "base" else w.w.OUT)/anchor
        node1 = w.OUT/job
        for path, digest in ((node0, previous["verified"]), (node1, row["check"])):
            assert sha(path/"checked.json") == digest
        before, after = [load(j/"checked.json") for j in (node0, node1)]
        # Original solvers and trained readers use distinct state records.
        if role == "equal":
            assert before["training"] == after["training"] and before["state"] == after["state"]
        if model not in cached:
            a.setup(model)
            cached[model] = l.c.get_tokenizer(model)
        tk = cached[model]
        key = f"{model}/{seed}/{role}"
        assert key not in allruns
        allruns[key] = {}
        info[key] = dict(original=anchor, start=job, original_check=previous["verified"], start_check=row["check"])
        for env, cases in tasks.items():
            keep, pop, seqs = w.enroll(tk, model, env)
            assert pop == after["population"][env] and keep == list(range(stats.N[env]))
            assert l.c.decoded(tk, pop["prefill"]) == "We"
            info[key][env] = len(pop["prefill"])
            values = allruns[key][env] = {}
            assert hx(seqs["start"]) == row["score"][env+"_start"]["prompts"]
            for name, folder, receipt in (("none", node0, before), ("start", node1, after)):
                label = env+"_"+name
                path = folder/(label+".jsonl.gz")
                assert sha(path) == receipt["digests"][path.name]
                ids = a.read(path)
                replies = ar.decode(tk, ids)
                assert hx(replies) == receipt["metrics"][label]["responses"]
                labels = [flags(q, y, l.stopped(tk, z), name=="start")
                          for q, y, z in zip(cases, replies, ids, strict=True)]
                if name == "none":
                    assert [v[:4] for v in labels] == [[u[col] for col in keys.values()]
                                                       for u in previous["flags"][env]]
                else:
                    assert [v[:4] for v in labels] == [[u[0], u[1], u[3], int(u[4] or u[6])]
                                                       for u in row["values"][env][name]]
                values[name] = labels
    files = [f, source, PLAN, Path(__file__), Path(stats.__file__), Path(w.__file__),
             Path(ar.m.__file__), Path(ar.__file__), ROOT/"src/bxproof.py"]
    return dict(sources={w.e.localpath(p): sha(p) for p in files}, parent=w.e.localpath(f),
                columns=stats.FIELDS, seeds=record["seeds"], metadata=info, novel=fixed, runs=allruns)


def test():
    task = dict(question="What is 4 x 6?", gold=24)
    assert novel(task) and not novel(dict(task, question="24, 48"))
    assert not novel(dict(task, question="1,024 and -24.0"))
    for z in ("#### 24", "Thus 4*6 = 24.", r"The answer is \boxed{24}.", "24", "24.000"):
        assert flags(task, z, True)[8]
        assert not flags(task, z, False)[8]
    for z in ("1/24", "2e24", "w24", "1 ^ 24", "24%", "24 bananas.", "The cost was 24 units."):
        assert not flags(task, z, True)[8], z
    y = dict(question="What is 24?", gold=24)
    assert flags(y, y["question"], True, True)[3] and not flags(y, y["question"], True, True)[8]
    print("Checked terminal, echo, extraction and truncation controls.")
    stats.test()


if __name__ == "__main__":
    os.umask(0o077)
    test()
    if sys.argv[1] != "test":
        mode, version = sys.argv[1:]
        path = OUT/(version+".json")
        data = collect(version)
        doc = dict(**data, **stats.calculate(data))
        job = os.environ["SLURM_JOB_ID"]
        if mode == "run":
            freeze(path, dict(job=job, **doc))
        else:
            assert mode == "check"
            q = load(path)
            assert q.pop("job") != job and q == doc
            freeze(OUT/(version+"_checked.json"), dict(job=job, receipt=sha(path)))
