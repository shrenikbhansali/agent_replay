"""Pin two public task archives and verify the reference implementations.

Keep the isolated test code and the public problem text in different files.
Only the public manifest and its fingerprint travel to generation workers.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import ast
import os

from tiebench import hx, load_json, save_json, sha256_file
from . import NEW, ROOT, REPORT, RUN
from . import plus_eval, python_eval
from .apps_data import normalize
from .banks import load_panel
from .check_credit import sample
from .name_design import FIT

PROTOCOL = "0274621ad31b2a6a5b8ff2a934959d4af8c6c371be72c6afe43fb5438c1e9503"
TASKS = ("humanevalplus", "mbppplus")
SIZES = dict(zip(TASKS, (164, 378), strict=True))
SOURCES = {
    "humanevalplus": (
        "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
        "data/test-00000-of-00001-5973903632b82d40.parquet",
        "4436f5c03d77c17e0cbc57543b90665b5c1266f55a43992a5ed7922cd34a7558",
    ),
    "mbppplus": (
        "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
        "data/test-00000-of-00001-d5781c9c51e02795.parquet",
        "dc20030b3788fccf617444edcb34138ef13d7e4fafd17bfcb8c1279dbb12399b",
    ),
}
KEY = "evalplus"
HOME = REPORT / KEY
LIVE = RUN / KEY
DATA = NEW / KEY
PROMPTS = DATA / "questions.json"
TESTS = DATA / "tests.json"
REF = HOME / "reference.json"
MARK = HOME / "checked.json"


def pin():
    assert sha256_file(ROOT / "prereg/v4_evalplus.md") == PROTOCOL


def files():
    return {
        "source": sha256_file(__file__),
        "runner": sha256_file(plus_eval.__file__),
        "limits": sha256_file(python_eval.__file__),
    }


def fetch():
    import urllib.request

    DATA.mkdir(parents=True, exist_ok=True)
    for ds, (revision, pointer, h) in SOURCES.items():
        path = DATA / (ds + ".parquet")
        if not path.exists():
            url = f"https://huggingface.co/datasets/evalplus/{ds}/resolve/{revision}/{pointer}"
            temp = path.with_suffix(".partial")
            urllib.request.urlretrieve(url, temp)
            assert sha256_file(temp) == h
            temp.replace(path)
        assert sha256_file(path) == h


def convert(dataset, row):
    uid = f"{dataset}/{row['task_id']}"
    if dataset == "humanevalplus":
        name = row["entry_point"]
        text = f"Implement the function {name} as described in its specification."
        starter = row["prompt"].strip()
        ref = row["prompt"] + row["canonical_solution"]
        assert any(
            isinstance(n, ast.FunctionDef) and n.name == name
            for n in ast.walk(ast.parse(starter))
        )
    else:
        listed = "\n".join(row["test_list"])
        imports = "\n".join(row["test_imports"])
        fns = {
            z.name
            for z in ast.walk(ast.parse(row["code"]))
            if isinstance(z, ast.FunctionDef)
        }
        calls = {
            z.func.id
            for z in ast.walk(ast.parse(listed))
            if isinstance(z, ast.Call) and isinstance(z.func, ast.Name)
        }
        (name,) = fns & calls
        text = (
            row["prompt"].strip()
            + "\n\nExamples:\n"
            + (imports + "\n" if imports else "")
            + listed
        )
        starter = "# Required function: " + name
        ref = imports + "\n" + row["code"]
    assert name.isidentifier() and len(row["test"]) > 100
    prompt = dict(
        id=uid,
        task=dataset,
        testtype="functional",
        question_title=name,
        question_content=text,
        starter_code=starter,
    )
    tests = dict(id=uid, dataset=dataset, name=name, suite=row["test"])
    return prompt, tests, ref


def load():
    import pyarrow.parquet as pq

    pub = []
    secret = []
    refs = []
    seen = []
    for ds, (_, _, h) in SOURCES.items():
        path = DATA / (ds + ".parquet")
        assert sha256_file(path) == h
        rows = pq.read_table(path).to_pylist()
        assert len(rows) == SIZES[ds]
        for row in rows:
            prompt, case, ref = convert(ds, row)
            pub.append(prompt)
            secret.append(case)
            refs.append(ref)
            seen.append(normalize(row["prompt"]))
    assert len(pub) == len({q["id"] for q in pub}) == 542
    prior = load_panel("lcb", "train", [])
    assert list(prior.hashes.values()) == [FIT["python"]]
    overlaps = {}
    for seed in (142701, 142702, 142703, 155101, 155102, 155103):
        cohort = sample("lcb", prior.rows, seed)[:216]
        assert len(cohort) == 216
        old = {normalize(t["question_content"]) for t in cohort}
        overlaps[str(seed)] = sum(q in old for q in seen)
    return pub, secret, refs, overlaps


def compare(code_cases):
    code, case = code_cases
    a = plus_eval.evaluate(code, case)
    b = plus_eval.evaluate(code, case)
    return dict(pass_both=a == b == "pass", first=a, second=b, stable=a == b)


def check(write):
    pin()
    plus_eval.smoke()
    public, private, refs, overlap = load()
    job = os.environ["SLURM_JOB_ID"]
    if write and not (PROMPTS.exists() or TESTS.exists()):
        save_json(PROMPTS, public, privacy_check=False)
        save_json(TESTS, private, privacy_check=False)
    assert public == load_json(PROMPTS) and private == load_json(TESTS)
    with ThreadPoolExecutor(6) as pool:
        scores = list(pool.map(compare, zip(refs, private, strict=True)))
    result = {}
    for ds in TASKS:
        z = [s for s, r in zip(scores, public, strict=True) if r["task"] == ds]
        result[ds] = dict(
            n=len(z),
            both=sum(x["pass_both"] for x in z),
            first=dict(Counter(t["first"] for t in z)),
            second=dict(Counter(t["second"] for t in z)),
            disagreements=sum(not t["stable"] for t in z),
        )
        print(ds, result[ds])
    proof = dict(
        protocol=PROTOCOL,
        proc=files(),
        index_sha=hx([r["id"] for r in public]),
        inputs={ds: list(v) for ds, v in SOURCES.items()},
        reference_digest=hx(refs),
        prompts_digest=sha256_file(PROMPTS),
        tests_digest=sha256_file(TESTS),
        grade=hx(scores),
        sizes=SIZES,
        coverage=result,
        overlaps=overlap,
    )
    stored = LIVE / "reference_12s.json"
    if write:
        save_json(stored, scores, privacy_check=False)
        save_json(REF, dict(proof=proof, job=job))
    record = load_json(REF)
    assert scores == load_json(stored) and record["proof"] == proof
    if not write:
        assert job != record["job"]
        save_json(
            MARK,
            dict(
                verified=True, source=sha256_file(REF), job=job, earlier=record["job"]
            ),
        )
    print("reference coverage", proof["coverage"], "overlap", overlap)


def verified():
    pin()
    mark = load_json(MARK)
    assert mark["verified"] and mark["source"] == sha256_file(REF)
    assert mark["job"] != mark["earlier"]
    record = load_json(REF)
    assert record["job"] == mark["earlier"]
    data = record["proof"]
    assert data["proc"] == files() and data["protocol"] == PROTOCOL
    return data


def public():
    data = verified()
    assert sha256_file(PROMPTS) == data["prompts_digest"]
    items = load_json(PROMPTS)
    assert hx([r["id"] for r in items]) == data["index_sha"]
    assert all(
        set(v)
        == {
            "id",
            "task",
            "testtype",
            "question_title",
            "question_content",
            "starter_code",
        }
        for v in items
    )
    return items


def private():
    data = verified()
    assert sha256_file(TESTS) == data["tests_digest"]
    cases = load_json(TESTS)
    assert hx([r["id"] for r in cases]) == data["index_sha"]
    validity = load_json(LIVE / "reference_12s.json")
    assert hx(validity) == data["grade"]
    return cases, [x["pass_both"] for x in validity]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fetch", "enroll", "check"))
    z = p.parse_args().action
    if z == "fetch":
        fetch()
    else:
        check(z == "enroll")
