"""Public SQL development splits from the separate 1209 enrollment.

Load already checked proposals from the earlier deployment study. Validate
its envelope and reject missing, reordered or inconsistent records.
"""

import numpy as np
from tiebench import load_json, sha256_file, save_json
from . import ARCHIVE, REPORT, RUN
from .banks import Panel, load_panel, crossfit

PATH = ARCHIVE / "results/program/1209"
SIZES = {"spider": (1034, 20), "bird": (1534, 11)}
MODELS = ("o37", "qwen3", "gemma412")
RELEASE = RUN / "published"


def public(task):
    proof = load_json(PATH / "verified.json")
    assert proof["receipt"] == sha256_file(PATH / "enrollment.json")
    assert proof["public"] == sha256_file(PATH / "public.json")
    pub = load_json(PATH / "public.json")[task]
    assert len(pub["goals"]) == SIZES[task][0] and len(pub["catalog"]) == SIZES[task][1]
    assert all(set(r) == {"id", "db", "q"} and r["db"] in pub["catalog"] for r in pub["goals"])
    return pub


def archive(task):
    pub = public(task)
    proof = load_json(PATH / "drafts_checked.json")
    assert proof["proposals"] == sha256_file(PATH / "proposals.json")
    assert proof["registered"] == sha256_file(PATH / "amended.json")
    assert proof["receipt"] == sha256_file(PATH / "drafts.json")
    bank = load_json(PATH / "proposals.json")
    assert set(proof["details"]) == set(bank) == set(MODELS)
    texts = {}
    grade = {}
    digests = {
        k: sha256_file(PATH / k)
        for k in ("verified.json", "drafts_checked.json", "public.json", "proposals.json")
    }
    for m, d in proof["details"].items():
        p = PATH / d["job"]
        assert d["check"] == sha256_file(p / "checked.json")
        checked = load_json(p / "checked.json")
        assert checked["job"] != checked["verifier"]
        assert checked["args"] == ["joint", m, "1", "draft", "0"]
        assert d["scores"] == sha256_file(p / "scores.json")
        assert checked["digests"]["answers.json"] == sha256_file(p / "answers.json")
        scores = load_json(p / "scores.json")
        assert scores["receipt"] == checked["receipt"] == sha256_file(p / "complete.json")
        assert (
            scores["grades"] == sha256_file(p / "grades.json")
            and scores["verifier"] == checked["verifier"]
        )
        digests[m] = scores["grades"]
        texts[m] = bank[m][task]
        assert texts[m] == load_json(p / "answers.json")[task]
        grade[m] = load_json(p / "grades.json")[task + "_none"]
    return pub, texts, grade, digests


def panel(task, models=MODELS, grade_name="success"):
    pub, texts, grade, digests = archive(task)
    rows = [dict(id=v["id"], db_id=v["db"], question=v["q"], evidence="") for v in pub["goals"]]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    ok = {}
    feasible = {}
    for m in models:
        if m not in MODELS:
            path = RELEASE / m
            record = load_json(path / "checked.json")
            assert record["public"] == digests["public.json"] and record["model"] == m
            assert sha256_file(path / "grades.json") == record["grades"]
            assert sha256_file(path / "proposals.json") == record["proposals"]
            digests[m] = record["grades"]
            digests[m + "_bank"] = record["proposals"]
            grade[m] = load_json(path / "grades.json")[task]
            texts[m] = load_json(path / "proposals.json")[task]
        assert [v["id"] for v in grade[m]] == ids and len(texts[m]) == len(ids)
        ok[m] = np.array([int(g[grade_name]) for g in grade[m]])
        feasible[m] = np.array([int(g["valid"]) for g in grade[m]])
        assert np.all(ok[m] <= feasible[m])
    return Panel(rows, grade, digests, np.array([r["db_id"] for r in rows]), ok, feasible, texts)


def census(task):
    p = panel(task)
    x = load_panel("bird", "train", ["o37"])
    y = load_panel("bird", "dev", ["o37"])
    normalize = lambda s: " ".join(s.lower().split())
    overlap = {}
    for k, v in [("fit", x), ("screen", y)]:
        forms = {normalize(r["question"]) for r in v.rows}
        overlap[k] = dict(
            db=len(set(p.cluster) & set(v.cluster)),
            normalized_question=sum(
                normalize(r["question"].split("\nEvidence\n")[0]) in forms for r in p.rows
            ),
        )
        assert not overlap[k]["db"]
    hits = {
        m: {k: sum(r[k] for r in p.by_model[m]) for k in ["success", "strict", "valid", "scorable"]}
        for m in MODELS
    }
    n = len(p.rows)
    choices = {}
    for active in [("qwen3", "o37"), ("gemma412", "o37"), ("gemma412", "qwen3"), MODELS]:
        solo, fb = crossfit(p, active)
        c = np.sum([p.ok[m] for m in active], axis=0)
        choices["-".join(active)] = dict(
            passes=np.bincount(c, minlength=len(active) + 1).tolist(),
            ranked=int(solo.sum()),
            feasible=int(fb.sum()),
            oracle=int((c > 0).sum()),
            both_executable_conflict=int(
                np.sum((c == 1) & np.min([p.signal[m] for m in active], axis=0).astype(bool))
            ),
        )
    print(task, n, hits, choices)
    return dict(
        corpus=task,
        n=n,
        clusters=len(set(p.cluster)),
        archive=p.hashes,
        overlap=overlap,
        grades=hits,
        lists=choices,
    )


if __name__ == "__main__":
    save_json(REPORT / "published_screen.json", {t: census(t) for t in SIZES}, overwrite=True)
